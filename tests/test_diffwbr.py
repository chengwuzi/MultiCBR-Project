import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp
import torch

from diffwbr import (
    DenoiseSettings,
    Denoiser,
    Diffusion,
    Probe,
    ScoreSettings,
    _implementation_hash,
    build_weights,
    denoising_loss,
    file_hash,
    final_test,
    fingerprint,
    grouped_probes,
    load_scores,
    lock_result,
    prepare_scores,
    probe_inputs,
    read_json,
    run_recommendation,
    score_edges,
    selection_report,
    train_denoiser,
    uniform_choice,
    write_json,
)
from models.MultiCBR import MultiCBR
from train import fit, test as evaluate
from utility import BundleTrainDataset, read_bundle_membership, read_pairs


CPU = torch.device("cpu")


def setUpModule():
    torch.set_num_threads(1)


def membership():
    return sp.csr_matrix(np.array([
        [1, 1, 1, 1, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 1],
        [0, 1, 0, 1, 0, 0, 1, 0],
        [0, 0, 1, 0, 0, 0, 0, 1],
    ], dtype=np.float32))


def model_conf():
    return dict(
        device=CPU, embedding_size=4, l2_reg=1e-5, num_users=3, num_bundles=5, num_items=8,
        num_layers=1, c_temp=.2, c_lambda=.05, aug_type="OP", UB_ratio=0., UI_ratio=0., BI_ratio=0.,
        fusion_weights=dict(modal_weight=[.4, .4, .2], UB_layer=[.5, .5],
                            UI_layer=[.5, .5], BI_layer=[.5, .5]),
    )


class MembershipAndWeightsTests(unittest.TestCase):
    def test_duplicates_missing_newline_and_invalid_rows(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = Path(root) / "Toy"
            dataset.mkdir()
            (dataset / "Toy_data_size.txt").write_text("2\t4\t15")
            source = dataset / "bundle_item.txt"
            source.write_text("0\t12\n0\t12\n3\t14")
            graph, duplicates = read_bundle_membership(root, "Toy")
            self.assertEqual(duplicates, 1)
            self.assertEqual(graph.shape, (4, 15))
            self.assertEqual(graph[3, 14], 1)
            self.assertEqual(graph.nnz, 2)
            for invalid in ("0\t1\n\n", "0\t15", "-1\t1", "1\t4\t5"):
                source.write_text(invalid)
                with self.assertRaises(ValueError):
                    read_pairs(source, (4, 15))
            source.write_text("")
            self.assertEqual(read_bundle_membership(root, "Toy")[0].nnz, 0)

    def test_weights_order_and_numerics(self):
        z = membership()
        scores = np.zeros(z.nnz, dtype=np.float32)
        first, stats = build_weights(z, scores, item_topk=2, gamma=3, seed=5)
        larger, _ = build_weights(z, scores, item_topk=3, gamma=3, seed=5)
        ratio, _ = build_weights(z, scores, ratio=.2, gamma=3, seed=5)
        np.testing.assert_array_equal(first.getrow(0).data, ratio.getrow(0).data)
        self.assertEqual(np.count_nonzero(ratio.getrow(3).data > 1), 1)
        self.assertTrue(np.all(larger.data[first.data > 1] > 1))
        np.testing.assert_array_equal(first.indices, z.indices)
        np.testing.assert_array_equal(first.indptr, z.indptr)
        pooled = MultiCBR(model_conf(), [sp.csr_matrix((3, 5)), sp.csr_matrix((3, 8)), z],
                          weighted_bi=first).BI_aggregation_graph_ori.to_dense().numpy()
        np.testing.assert_allclose(np.sort(pooled[0, :6]), [.1, .1, .1, .1, .3, .3], atol=1e-7)
        np.testing.assert_allclose(pooled.sum(axis=1), [1, 0, 1, 1, 1], atol=1e-7)
        self.assertTrue(np.isfinite(pooled).all())
        self.assertEqual(stats["all_selected_rate"], .5)
        self.assertEqual(stats["changed_pool_rows_rate"], .5)

    def test_decimal_k_and_large_finite_weights(self):
        row = sp.csr_matrix(np.ones((1, 100), dtype=np.float32))
        weighted, _ = build_weights(row, np.arange(100), ratio=.07)
        self.assertEqual(np.count_nonzero(weighted.data > 1), 7)
        z = membership()
        weighted, _ = build_weights(z, np.arange(z.nnz), item_topk=2, gamma=3e38)
        graphs = [sp.eye(3, 5, dtype=np.float32, format="csr"), sp.eye(3, 8, dtype=np.float32, format="csr"), z]
        pooled = MultiCBR(model_conf(), graphs, weighted).BI_aggregation_graph_ori.to_dense()
        torch.testing.assert_close(pooled.sum(dim=1), torch.tensor([1., 0., 1., 1., 1.]))

    def test_impossible_negative_sampling_fails_before_iteration(self):
        graph = sp.csr_matrix(np.array([[1, 1, 0]], dtype=np.float32))
        for count in (0, 2):
            with self.assertRaises(ValueError):
                BundleTrainDataset({}, [(0, 0), (0, 1)], graph, 3, None, None, count)
        valid = BundleTrainDataset({}, [(0, 0), (0, 1)], graph, 3, None, None)
        self.assertEqual(valid[0][1].tolist(), [0, 2])

    def test_baseline_regression_and_ed_shared_source(self):
        torch.manual_seed(5)
        z = membership()
        ub = sp.eye(3, 5, dtype=np.float32, format="csr")
        ui = sp.eye(3, 8, dtype=np.float32, format="csr")
        raw = [ub, ui, z]
        conf = model_conf()
        scores = np.arange(z.nnz)
        a1, _ = build_weights(z, scores, item_topk=2, gamma=1)
        a3, _ = build_weights(z, scores, item_topk=2, gamma=3)
        baseline = MultiCBR(conf, raw)
        gamma1 = MultiCBR(conf, raw, a1)
        gamma1.load_state_dict(baseline.state_dict())
        reps0 = baseline.get_multi_modal_representations(test=True)
        reps1 = gamma1.get_multi_modal_representations(test=True)
        errors = [
            (baseline.BI_aggregation_graph_ori.to_dense() - gamma1.BI_aggregation_graph_ori.to_dense()).abs().max(),
            *((v - w).abs().max() for v, w in zip(reps0, reps1)),
            (baseline.evaluate(reps0, torch.arange(3)) - gamma1.evaluate(reps1, torch.arange(3))).abs().max(),
        ]
        self.assertEqual(max(x.item() for x in errors), 0.0)
        print("gamma=1 max abs error: pooling, user and bundle representations, scores =", [x.item() for x in errors])
        pool = MultiCBR(conf, raw, a3)
        expanded = MultiCBR(conf, raw, a3, "pool_and_bi")
        pool.load_state_dict(baseline.state_dict())
        expanded.load_state_dict(baseline.state_dict())
        self.assertTrue(torch.equal(pool.BI_propagation_graph_ori.to_dense(),
                                    baseline.BI_propagation_graph_ori.to_dense()))
        self.assertFalse(torch.equal(expanded.BI_propagation_graph_ori.to_dense(),
                                     baseline.BI_propagation_graph_ori.to_dense()))
        self.assertTrue(torch.equal(pool.BI_aggregation_graph.to_dense(), pool.BI_aggregation_graph_ori.to_dense()))
        self.assertFalse(torch.equal(reps0[1], pool.get_multi_modal_representations(test=True)[1]))

        ed = dict(conf, aug_type="ED", BI_ratio=.5)
        with patch("models.MultiCBR.np_edge_dropout", side_effect=lambda data, _: data):
            varied = MultiCBR(ed, raw, a3)
        self.assertTrue(torch.equal(varied.BI_aggregation_graph.to_dense(), pool.BI_aggregation_graph_ori.to_dense()))
        with patch("models.MultiCBR.np_edge_dropout", side_effect=lambda data, _: np.zeros_like(data)):
            varied((torch.tensor([[0], [1]]), torch.tensor([[0, 1], [1, 2]])), ED_drop=True)
        self.assertEqual(torch.count_nonzero(varied.BI_aggregation_graph.to_dense()).item(), 0)
        self.assertTrue(torch.equal(varied.BI_aggregation_graph_ori.to_dense(), pool.BI_aggregation_graph_ori.to_dense()))
        with patch("models.MultiCBR.np_edge_dropout", side_effect=lambda data, _: data):
            varied((torch.tensor([[0], [1]]), torch.tensor([[0, 1], [1, 2]])), ED_drop=True)
        self.assertTrue(torch.equal(varied.BI_aggregation_graph.to_dense(), pool.BI_aggregation_graph_ori.to_dense()))


class DiffusionTests(unittest.TestCase):
    def test_marginals_and_endpoint(self):
        x0 = torch.tensor([[0., 1.]]).repeat(40000, 1)
        t = torch.full((len(x0),), 5)
        for mode in ("deletion", "gaussian", "binary"):
            process = Diffusion(mode, steps=10, prior=.2)
            xt = process.corrupt(x0, t, torch.Generator().manual_seed(2))
            a = process.alpha(torch.tensor(5.)).item()
            if mode == "gaussian":
                np.testing.assert_allclose(xt.mean(0), [0., a**.5], atol=.015)
                np.testing.assert_allclose(xt.var(0), [1-a, 1-a], atol=.02)
            else:
                prior = .2 if mode == "binary" else 0.
                np.testing.assert_allclose(xt.mean(0), [(1-a)*prior, a+(1-a)*prior], atol=.015)
        ones = torch.ones((3, 2))
        self.assertEqual(Diffusion(steps=4).corrupt(ones, torch.full((3,), 4)).sum(), 0)

    def test_reverse_kernels(self):
        xt = torch.tensor([[0., 1.]])
        estimate = torch.tensor([[.6, .3]])
        deletion = Diffusion(steps=4)
        torch.testing.assert_close(deletion.reverse_parameters(xt, torch.tensor([2]), estimate),
                                   torch.tensor([[.3, 1.]]))
        torch.testing.assert_close(deletion.reverse_parameters(xt, torch.tensor([1]), estimate),
                                   torch.tensor([[.6, 1.]]))
        for prior in (.15, .5):
            binary = Diffusion("binary", steps=4, prior=prior)
            for t in (1, 2, 4):
                at, ap = 1 - t/4, 1 - (t-1)/4
                k = at / ap
                expected = []
                for obs, pred in zip((0, 1), estimate[0]):
                    posterior = []
                    for original in (0, 1):
                        previous = ap * original + (1-ap) * prior
                        p0, p1 = (1-k)*prior, k+(1-k)*prior
                        left = (p0 if obs else 1-p0)*(1-previous)
                        right = (p1 if obs else 1-p1)*previous
                        posterior.append(right/(left+right))
                    expected.append((1-pred.item())*posterior[0] + pred.item()*posterior[1])
                torch.testing.assert_close(binary.reverse_parameters(xt, torch.tensor([t]), estimate),
                                           torch.tensor([expected]))
        gauss = Diffusion("gaussian", steps=4)
        generator = torch.Generator().manual_seed(8)
        before = generator.get_state().clone()
        torch.testing.assert_close(gauss.reverse_step(xt, torch.tensor([1]), estimate, generator), estimate)
        self.assertTrue(torch.equal(before, generator.get_state()))
        for t in (2, 4):
            a, previous = np.exp(-5*t/4), np.exp(-5*(t-1)/4)
            beta = 1 - a/previous
            mean, variance = gauss.reverse_parameters(xt, torch.tensor([t]), estimate)
            torch.testing.assert_close(mean, (previous**.5*beta*estimate + (a/previous)**.5*(1-previous)*xt)/(1-a))
            self.assertAlmostEqual(variance.item(), beta*(1-previous)/(1-a), places=6)
        for decay in (1e-9, 1000.0):
            process = Diffusion("gaussian", steps=4, gaussian_decay=decay)
            mean, variance = process.reverse_parameters(xt, torch.tensor([4]), estimate)
            self.assertTrue(torch.isfinite(mean).all())
            self.assertTrue(torch.isfinite(variance).all())
            self.assertGreater(variance.item(), 0)

    def test_grouped_coverage_no_target_leakage_and_all_losses(self):
        z = membership()
        all_rows = torch.from_numpy(z.toarray())
        settings = ScoreSettings(repeats=2, batch_size=3)
        for mode in ("deletion", "gaussian", "binary"):
            process = Diffusion(mode, steps=5, prior=.15)
            model = Denoiser(z.shape[1], steps=5, hidden=4, time_dim=2)
            t = torch.arange(1, 6)
            xt = process.corrupt(all_rows, t)
            loss = denoising_loss(model(xt, t), all_rows, xt, mode, 3)
            loss.backward()
            self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters()))
            probes = list(grouped_probes(z, process, settings, np.random.default_rng(settings.seed)))
            counts = Counter(edge for probe in probes for edge in probe.edges)
            self.assertTrue(all(count == 2 for count in counts.values()))
            self.assertTrue(all(len(probe.edges) < z.indptr[probe.row+1]-z.indptr[probe.row] for probe in probes))
            probe = Probe(probes[0].row, probes[0].edges, probes[0].step)
            changed = z.copy()
            changed.data[probe.edges] = 0
            left, *_ = probe_inputs(z, process, [probe], "grouped", torch.Generator().manual_seed(4), CPU)
            right, *_ = probe_inputs(changed, process, [probe], "grouped", torch.Generator().manual_seed(4), CPU)
            torch.testing.assert_close(left, right, rtol=0, atol=0)
            scores, coverage, _ = score_edges(z, process, model, settings, CPU, 3)
            scores2, _, _ = score_edges(z, process, model, settings, CPU, 3)
            np.testing.assert_array_equal(scores, scores2)
            self.assertEqual(int(coverage.sum()), 22)
            method = "natural_masked" if mode == "deletion" else "direct"
            _, coverage, _ = score_edges(z, process, model, ScoreSettings(method=method, repeats=1), CPU)
            self.assertEqual(int(np.count_nonzero(coverage)), z.nnz - 1)

    def test_cache_fingerprints_follow_their_implementation_sections(self):
        source = (Path(__file__).resolve().parents[1] / "diffwbr" / "__init__.py").read_bytes()
        source = source.replace(b"\r\n", b"\n")
        sections = ("diffusion", "pipeline", "edge_scores")

        def hashes(content):
            with patch.object(Path, "read_bytes", return_value=content):
                return tuple(_implementation_hash(f"diffwbr/{section}.py") for section in sections)

        baseline = hashes(source)
        self.assertEqual(hashes(source.replace(b"\n", b"\r\n")), baseline)
        self.assertEqual(hashes(source + b"\n# An experiment-only edit\n"), baseline)
        changed_weights = hashes(source.replace(b"\n# Bundle weights\n", b"\n# Bundle weights\n# Edit\n", 1))
        self.assertEqual(changed_weights, baseline)
        changed_scoring = hashes(source.replace(b"\n# Edge scoring\n", b"\n# Edge scoring\n# Edit\n", 1))
        self.assertEqual(changed_scoring[:2], baseline[:2])
        self.assertNotEqual(changed_scoring[2], baseline[2])
        changed_diffusion = hashes(source.replace(b"\n# Diffusion and denoising\n",
                                                 b"\n# Diffusion and denoising\n# Edit\n", 1))
        self.assertNotEqual(changed_diffusion[0], baseline[0])

    def test_score_cache_reuse_and_rejection(self):
        z = membership()
        denoise = DenoiseSettings(steps=2, epochs=1, hidden=4, time_dim=2, batch_size=3)
        settings = ScoreSettings(repeats=1)
        with tempfile.TemporaryDirectory() as path:
            original = prepare_scores(z, denoise, settings, path, CPU)
            digest = file_hash(original)
            with patch("diffwbr.denoising_loss", side_effect=AssertionError("cache retrained")):
                hit = prepare_scores(z, denoise, settings, path, CPU, train_missing=False)
            self.assertEqual(hit, original)
            self.assertEqual(file_hash(hit), digest)
            scores, _ = load_scores(hit, z)
            for k in (1, 2):
                build_weights(z, scores, item_topk=k)
            altered = z.tolil()
            altered[1, 3] = 1
            with self.assertRaises(ValueError):
                load_scores(hit, altered.tocsr())
            with self.assertRaises(ValueError):
                load_scores(hit, z, {"wrong": True})

    def test_denoiser_resume_matches_uninterrupted_training(self):
        z = membership()
        settings = DenoiseSettings(steps=3, epochs=2, hidden=4, time_dim=2, batch_size=3)
        with tempfile.TemporaryDirectory() as path:
            interrupted = Path(path) / "interrupted"
            calls = 0

            def interrupt_after_epoch(*args, **kwargs):
                nonlocal calls
                if calls == 2:
                    raise RuntimeError("interrupted after first epoch")
                calls += 1
                return denoising_loss(*args, **kwargs)

            with patch("diffwbr.denoising_loss", side_effect=interrupt_after_epoch):
                with self.assertRaisesRegex(RuntimeError, "interrupted after first epoch"):
                    train_denoiser(z, settings, interrupted, CPU)
            # A partially trained denoiser is available for resume but cannot be scored.
            with self.assertRaises(FileNotFoundError):
                train_denoiser(z, settings, interrupted, CPU, train_missing=False)
            with patch("diffwbr.denoising_loss", wraps=denoising_loss) as loss:
                _, _, restored, _, _, _, epochs = train_denoiser(z, settings, interrupted, CPU)
            self.assertEqual(loss.call_count, 2)
            self.assertEqual([row["epoch"] for row in epochs], [1, 2])
            _, _, uninterrupted, _, _, _, _ = train_denoiser(z, settings, Path(path) / "uninterrupted", CPU)
            for key, value in restored.state_dict().items():
                torch.testing.assert_close(value, uninterrupted.state_dict()[key], rtol=0, atol=0)


class ExperimentTests(unittest.TestCase):
    def test_validation_resume_lock_and_test(self):
        with tempfile.TemporaryDirectory() as path:
            directory = Path(path) / "Toy"
            directory.mkdir()
            (directory / "Toy_data_size.txt").write_text("3\t40\t8")

            def write_pairs(name, pairs):
                (directory / name).write_text("".join(f"{u}\t{i}\n" for u, i in pairs))

            write_pairs("user_item.txt", [(0, 1), (1, 2), (2, 3)])
            write_pairs("bundle_item.txt", [(i, j % 8) for i in range(40) for j in (i, i+1)])
            write_pairs("user_bundle_train.txt", [(0, 0), (1, 1), (2, 2)])
            write_pairs("user_bundle_tune.txt", [(0, 3), (1, 4), (2, 5)])
            conf = model_conf()
            conf.pop("device")
            conf.update(
                dataset="Toy", data_path=path, seed=0, epochs=2, lr=.001, workers_train=0, workers_test=0,
                test_interval=5, ed_interval=1, batch_size_train=2, batch_size_test=2, drop_last=False,
                topk=[20, 40], neg_num=1, load_test=False, binary_bi=True, quiet=True,
            )

            def stop_after_first(model, data, config, opt, writer, **kwargs):
                fit(model, data, dict(config, epochs=1), opt, writer, **kwargs)
                raise RuntimeError("synthetic interruption")

            # There is no test file during either training invocation.
            with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
                run_recommendation(conf, "MultiCBR", CPU, Path(path)/"runs", stop_after_first, evaluate)
            run, result = run_recommendation(conf, "MultiCBR", CPU, Path(path)/"runs", fit, evaluate)
            self.assertEqual(result["epochs"], 2)
            self.assertEqual(result["steps"], 4)
            self.assertEqual(result["best"]["epoch"], 2)
            _, uninterrupted = run_recommendation(conf, "MultiCBR", CPU, Path(path)/"uninterrupted", fit, evaluate)
            self.assertEqual(result["best"], uninterrupted["best"])
            with self.assertRaises(FileNotFoundError):
                final_test(run, CPU, evaluate)
            write_pairs("user_bundle_test.txt", [(0, 6), (1, 7), (2, 8)])
            lock_result(run)
            self.assertEqual(final_test(run, CPU, evaluate)["metrics"]["recall@40"], 1.)
            write_pairs("user_bundle_tune.txt", [(0, 30), (1, 31), (2, 32)])
            with self.assertRaisesRegex(ValueError, "Training inputs changed"):
                final_test(run, CPU, evaluate)

    def test_resume_repairs_checkpoint_publication_after_commit(self):
        with tempfile.TemporaryDirectory() as path:
            dataset = Path(path) / "Toy"
            dataset.mkdir()
            for name, contents in {
                "Toy_data_size.txt": "1\t40\t2\n",
                "bundle_item.txt": "".join(f"{bundle}\t{bundle % 2}\n" for bundle in range(40)),
                "user_item.txt": "0\t0\n",
                "user_bundle_train.txt": "0\t0\n",
                "user_bundle_tune.txt": "0\t1\n",
            }.items():
                (dataset / name).write_text(contents)
            conf = dict(
                model_conf(), dataset="Toy", data_path=path, seed=0, epochs=1, lr=.001, workers_train=0,
                workers_test=0, test_interval=1, ed_interval=1, batch_size_train=2, batch_size_test=2,
                drop_last=False, topk=[20, 40], neg_num=1, binary_bi=True, quiet=True,
            )
            conf.pop("device")
            output = Path(path) / "runs"
            with patch("diffwbr.publish_best", side_effect=RuntimeError("interrupted before publication")):
                with self.assertRaisesRegex(RuntimeError, "interrupted before publication"):
                    run_recommendation(conf, "MultiCBR", CPU, output, fit, evaluate)
            pending, = output.rglob("best.pending.pt")
            digest = file_hash(pending)
            self.assertFalse(pending.with_name("best.pt").exists())
            with patch("train.MultiCBR.forward", side_effect=AssertionError("committed epoch was replayed")):
                run, result = run_recommendation(conf, "MultiCBR", CPU, output, fit, evaluate)
            self.assertEqual(result["checkpoint_sha256"], digest)
            self.assertEqual(file_hash(run / "best.pt"), digest)
            self.assertEqual(read_json(lock_result(run))["validation"], result["best"])

    def test_incomplete_studies_cannot_feed_selection(self):
        with tempfile.TemporaryDirectory() as path:
            report = Path(path) / "grid.json"
            plan = {"command": "grid", "seeds": [0], "datasets": ["Youshu"], "modes": ["deletion"],
                    "input_hashes": {"Youshu": {"bundle_item.txt": "fixture"}}}
            jobs = [{"status": "complete", "dataset": "Youshu", "seed": 0,
                     "variant": {"mode": "deletion"}, "run": "fixture",
                     "best": {"recall@20": .1, "ndcg@20": .1, "recall@40": .2, "ndcg@40": .2}}]
            write_json(report, {"study_id": fingerprint(plan), "status": "incomplete", "plan": plan, "jobs": jobs})
            with self.assertRaisesRegex(ValueError, "completed validation study"):
                selection_report(report, "search")
            write_json(report, {"study_id": fingerprint(plan), "plan": plan, "jobs": jobs})
            with self.assertRaisesRegex(ValueError, "all source grid groups"):
                selection_report(report, "compare")
        self.assertIsNone(uniform_choice([], ["Youshu", "NetEase"], ["deletion", "gaussian", "binary"]))


if __name__ == "__main__":
    unittest.main()
