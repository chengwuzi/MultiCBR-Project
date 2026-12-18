#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import random
import numpy as np
import scipy.sparse as sp 

import torch
from torch.utils.data import Dataset, DataLoader, get_worker_info


def read_data_size(path, name):
    stem = name.split("_")[0]
    filename = os.path.join(path, name, f"{stem}_data_size.txt")
    with open(filename, encoding="utf-8") as stream:
        sizes = tuple(int(value) for value in stream.readline().split()[:3])
    if len(sizes) != 3 or min(sizes) <= 0:
        raise ValueError(f"{filename}: expected positive user, bundle and item counts")
    return sizes


def read_pairs(filename, shape):
    pairs = []
    with open(filename, encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row, col = map(int, line.rstrip("\r\n").split("\t"))
            except ValueError as error:
                raise ValueError(f"{filename}:{line_number}: expected two tab-separated IDs") from error
            if not (0 <= row < shape[0] and 0 <= col < shape[1]):
                raise ValueError(f"{filename}:{line_number}: IDs {(row, col)} outside {shape}")
            pairs.append((row, col))
    return pairs


def pair_graph(pairs, shape):
    coords = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    return sp.csr_matrix((np.ones(len(pairs), dtype=np.float32), coords.T), shape=shape)


def read_bi(path, name, num_bundles, num_items):
    shape = (num_bundles, num_items)
    pairs = read_pairs(os.path.join(path, name, "bundle_item.txt"), shape)
    return pairs, pair_graph(pairs, shape)


def binary_membership(graph):
    graph = graph.astype(np.float32).tocsr(copy=True)
    graph.sum_duplicates()
    graph.eliminate_zeros()
    graph.sort_indices()
    if not np.isfinite(graph.data).all() or (graph.data <= 0).any():
        raise ValueError("B-I membership requires finite, positive stored values")
    graph.data.fill(1)
    return graph


def read_bundle_membership(path, name):
    """Read B-I only, without opening recommendation data or labels."""
    _, num_bundles, num_items = read_data_size(path, name)
    pairs, graph = read_bi(path, name, num_bundles, num_items)
    return binary_membership(graph), len(pairs) - graph.nnz


def print_statistics(X, string):
    print('>'*10 + string + '>'*10 )
    print('Average interactions', X.sum(1).mean(0).item())
    nonzero_row_indice, nonzero_col_indice = X.nonzero()
    unique_nonzero_row_indice = np.unique(nonzero_row_indice)
    unique_nonzero_col_indice = np.unique(nonzero_col_indice)
    print('Non-zero rows', len(unique_nonzero_row_indice)/X.shape[0])
    print('Non-zero columns', len(unique_nonzero_col_indice)/X.shape[1])
    print('Matrix density', len(nonzero_row_indice)/(X.shape[0]*X.shape[1]))


class BundleTrainDataset(Dataset):
    def __init__(self, conf, u_b_pairs, u_b_graph, num_bundles, u_b_for_neg_sample, b_b_for_neg_sample, neg_sample=1):
        self.conf = conf
        self.u_b_pairs = u_b_pairs
        self.u_b_graph = u_b_graph
        self.num_bundles = num_bundles
        if not isinstance(neg_sample, int) or isinstance(neg_sample, bool) or neg_sample < 1:
            raise ValueError("neg_num must be a positive integer")
        # The training graph has one CSR coordinate per observed pair, even with duplicate rows.
        if np.any(np.diff(u_b_graph.indptr) > num_bundles - neg_sample):
            raise ValueError("A training user has too few unseen bundles for the requested negative samples")
        self.neg_sample = neg_sample
        self.sampling_rng = None

        self.u_b_for_neg_sample = u_b_for_neg_sample
        self.b_b_for_neg_sample = b_b_for_neg_sample


    def __getitem__(self, index):
        user_b, pos_bundle = self.u_b_pairs[index]
        all_bundles = [pos_bundle]
        rng = self.sampling_rng
        if rng is None or get_worker_info() is not None:
            # PyTorch seeds NumPy separately in each DataLoader worker.
            rng = np.random

        while len(all_bundles) <= self.neg_sample:
            i = rng.randint(self.num_bundles)
            if self.u_b_graph[user_b, i] == 0 and i not in all_bundles:
                all_bundles.append(i)

        return torch.LongTensor([user_b]), torch.LongTensor(all_bundles)


    def __len__(self):
        return len(self.u_b_pairs)


class BundleTestDataset(Dataset):
    def __init__(self, u_b_pairs, u_b_graph, u_b_graph_train, num_users, num_bundles):
        self.u_b_pairs = u_b_pairs
        self.u_b_graph = u_b_graph
        self.train_mask_u_b = u_b_graph_train

        self.num_users = num_users
        self.num_bundles = num_bundles

        self.users = torch.arange(num_users, dtype=torch.long).unsqueeze(dim=1)
        self.bundles = torch.arange(num_bundles, dtype=torch.long)


    def __getitem__(self, index):
        u_b_grd = torch.from_numpy(self.u_b_graph[index].toarray()).squeeze()
        u_b_mask = torch.from_numpy(self.train_mask_u_b[index].toarray()).squeeze()

        return index, u_b_grd, u_b_mask


    def __len__(self):
        return self.u_b_graph.shape[0]


class Datasets():
    def __init__(self, conf):
        self.path = conf['data_path']
        self.name = conf['dataset']
        batch_size_train = conf['batch_size_train']
        batch_size_test = conf['batch_size_test']

        self.num_users, self.num_bundles, self.num_items = self.get_data_size()

        b_i_pairs, b_i_graph = self.get_bi()
        u_i_pairs, u_i_graph = self.get_ui()

        u_b_pairs_train, u_b_graph_train = self.get_ub("train")
        u_b_pairs_val, u_b_graph_val = self.get_ub("tune")
        load_test = conf.get("load_test", True)
        validate_splits = conf.get("validate_splits", False)
        if validate_splits and u_b_graph_train.multiply(u_b_graph_val).nnz:
            raise ValueError("U-B train and tune share interactions")

        u_b_for_neg_sample, b_b_for_neg_sample = None, None

        self.bundle_train_data = BundleTrainDataset(conf, u_b_pairs_train, u_b_graph_train, self.num_bundles, u_b_for_neg_sample, b_b_for_neg_sample, conf["neg_num"])
        self.bundle_val_data = BundleTestDataset(u_b_pairs_val, u_b_graph_val, u_b_graph_train, self.num_users, self.num_bundles)
        self.bi_duplicate_edges = len(b_i_pairs) - b_i_graph.nnz
        if conf.get("binary_bi", False):
            b_i_graph = binary_membership(b_i_graph)
        self.graphs = [u_b_graph_train, u_i_graph, b_i_graph]

        drop_last = conf.get("drop_last", True)
        seed = conf.get("seed")
        generator = torch.Generator().manual_seed(seed) if seed is not None else None
        self.train_loader = DataLoader(
            self.bundle_train_data, batch_size=batch_size_train, shuffle=True,
            num_workers=conf.get("workers_train", 10), drop_last=drop_last, generator=generator,
        )
        workers_test = conf.get("workers_test", 20)
        val_generator = torch.Generator().manual_seed(seed + 1) if seed is not None else None
        self.val_loader = DataLoader(self.bundle_val_data, batch_size=batch_size_test,
                                     num_workers=workers_test, generator=val_generator)
        if load_test:
            u_b_pairs_test, u_b_graph_test = self.get_ub("test")
            if validate_splits and (u_b_graph_train.multiply(u_b_graph_test).nnz
                                    or u_b_graph_val.multiply(u_b_graph_test).nnz):
                raise ValueError("U-B test shares interactions with train or tune")
            self.bundle_test_data = BundleTestDataset(
                u_b_pairs_test, u_b_graph_test, u_b_graph_train, self.num_users, self.num_bundles,
            )
            test_generator = torch.Generator().manual_seed(seed + 2) if seed is not None else None
            self.test_loader = DataLoader(self.bundle_test_data, batch_size=batch_size_test,
                                          num_workers=workers_test, generator=test_generator)


    def get_data_size(self):
        return read_data_size(self.path, self.name)


    def get_bi(self):
        b_i_pairs, b_i_graph = read_bi(self.path, self.name, self.num_bundles, self.num_items)
        print_statistics(b_i_graph, 'B-I statistics')

        return b_i_pairs, b_i_graph


    def get_ui(self):
        shape = (self.num_users, self.num_items)
        u_i_pairs = read_pairs(os.path.join(self.path, self.name, "user_item.txt"), shape)
        u_i_graph = pair_graph(u_i_pairs, shape)
        print_statistics(u_i_graph, 'U-I statistics')

        return u_i_pairs, u_i_graph


    def get_ub(self, task):
        shape = (self.num_users, self.num_bundles)
        u_b_pairs = read_pairs(os.path.join(self.path, self.name, f"user_bundle_{task}.txt"), shape)
        u_b_graph = pair_graph(u_b_pairs, shape)
        print_statistics(u_b_graph, "U-B statistics in %s" %(task))

        return u_b_pairs, u_b_graph
