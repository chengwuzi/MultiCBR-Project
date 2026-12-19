# MultiCBR
Pytorch implementation for "MultiCBR: Multi-view Contrastive Learning for Bundle Recommendation"

### Environment

- OS: Ubuntu 18.04 or higher version
- python == 3.7.11 or above
- supported(tested) CUDA versions: 10.2
- Pytorch == 1.9.0 or above

### Run the code
To train MultiCBR on dataset NetEase with GPU 0, simply run:

    python train.py -g 0 -m MultiCBR -d NetEase
You can indicate GPU id or dataset with cmd line arguments, and the hyper-parameters are recorded in config.yaml. 





分支说明

MultiCBR-Raw: MultiCBR 的原始版本，未加任何改动；

MultiCBR-Base: 经过我处理的版本，加了一些便携性改动（环境配置，便携启动等），没有加框架优化的改动；后续CBR模型的改造均以此为基础

## DiffWBR

DiffWBR 离线学习捆绑成员的遮蔽恢复分数，按每个捆绑的排名提高选中物品的权重。默认只改变 U-I 视图从物品到捆绑的池化。恢复分数衡量给定其他成员时的可恢复性，推荐收益需要用配对实验验证。

扩散、评分缓存、边权和批量实验集中在 [diffwbr/__init__.py](diffwbr/__init__.py)，可作为一个文件阅读或上传审阅。合并沿用同一版代码的实验和缓存指纹，运行入口仍为 `train.py` 和 `diffwbr_cli.py`。缓存指纹按相关代码段计算，调整 Top-K 实现或实验调度时仍可复用扩散训练和评分缓存。

### 环境与最小流程

DiffWBR 使用 Python 3.9 或更新版本。Windows 上已验证 PyTorch 2.5.1 CPU、NumPy 2.0.1、SciPy 1.13.1。安装依赖后，用 `--device cpu` 或 `--device cuda:0` 指明设备。CUDA 实验需要与驱动兼容的 CUDA 版 PyTorch。

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python train.py -g 0 -m MultiCBR -d Youshu
python train.py -m MultiCBR -d Youshu --protocol validation --device cpu --workers 0
python diffwbr_cli.py train-denoiser -d Youshu --mode deletion --device cpu
python diffwbr_cli.py score -d Youshu --mode deletion --score-method grouped --device cpu
```

`score` 打印稀疏分数文件路径。PowerShell 中可将该路径赋给变量，用同一份分数运行两类 K。

```powershell
$scorePath = (python diffwbr_cli.py score -d Youshu --mode deletion --device cpu | Select-Object -Last 1)
python train.py -m DiffWBR -d Youshu --scores $scorePath --item-topk 5 --gamma 3 --device cpu --workers 0
python train.py -m DiffWBR -d Youshu --scores $scorePath --item-ratio 0.2 --gamma 3 --device cpu --workers 0
```

`score --train-missing` 可自动训练缺失的扩散器。`--rebuild-training` 和 `--rebuild-scores` 分别重建对应缓存。默认推荐协议按验证 Recall@20 选模，平局依次比较 NDCG@20 与较早 epoch。训练阶段只打开 train 和 tune 标签，最后一轮补做验证。原训练协议仍可用 `--protocol legacy`。

### 批量实验

第一批探索性实验使用 [74 组固定矩阵的批次脚本](experiments/README.md)。下方命令用于原有通用初筛、搜索和对照流程。

先查看默认矩阵和资源估算，再用 `--execute` 开始。每个数据集包含 Mean 和三种扩散方式各自的 fixed、ratio 共七个配置。默认以一个配对种子初筛。下面的 CUDA 命令应在 CUDA 环境运行，工程短跑可指定 CPU、减少 epoch，并把产物写入独立目录。估算采用给定的稠密吞吐量，推荐训练及稀疏图开销需要结合运行记录衡量。

```powershell
python diffwbr_cli.py grid --device cuda:0
python diffwbr_cli.py grid --device cuda:0 --execute --retries 1 --report runs_diffwbr/grid.json
python diffwbr_cli.py search --device cuda:0 --execute --from-report runs_diffwbr/grid.json --report runs_diffwbr/search.json
python diffwbr_cli.py compare --device cuda:0 --execute --from-report runs_diffwbr/search.json --seeds 0 1 2 --report runs_diffwbr/compare.json
```

在相同代码和配置下重跑相同命令会继续未完成的 run，保留已完成结果。扩散器从最近完整 epoch 恢复，推荐 run 恢复模型、Adam、随机状态和 ED 训练图。同一模型的最佳 checkpoint 随完整 epoch 提交，程序可在恢复时补发已提交的文件。单次失败可用 `--retries` 在同一批次重试。搜索先对 K 或比例粗搜，再搜倍数并检查邻近组合。上一级候选完成后才推进后一级。后续实验校验来源报告的完成状态、数据指纹和训练预算。相同原始权重矩阵会复用推荐结果，报告保留每个配方和复用关系。三套基准数据、三种扩散全部完成后，grid 才会给出三数据集平均相对 Recall@20 增益和统一方式。`compare` 可用 `--uniform-mode` 指定该方式。

对照批次包含匹配 K、倍数的 Random-K、Popularity-K、固定遮蔽率自编码器、替代评分、替代 scope 和 Mean。对照在各推荐种子下复用同一扩散训练种子与评分种子。按验证结果选定配置后，从报告中取对应 run 目录。明确锁定每个入选配置和配对 Mean 的 checkpoint，再运行独立测试。三种子的最终汇总应按同一数据集、同一配置执行。

```powershell
python diffwbr_cli.py lock <run-directory>
python diffwbr_cli.py final-test <run-directory> --device cuda:0
python diffwbr_cli.py final-summary <seed-0-run> <seed-1-run> <seed-2-run>
```

`manifest.json` 记录完整配置、源码和数据摘要及权重引用。`validation.csv` 和 `result.json` 记录指标、实际 epoch 和步数、耗时与峰值显存。`weights.npz` 保存重新加载推荐模型所需的未归一化 B-I 权重，`final-test.json` 记录锁定身份和测试数据摘要。

### 公式对应的实现

| 实现 | 公式与口径 |
|---|---|
| [扩散过程](diffwbr/__init__.py#L138) | Deletion 按 aₜ=1−t/T 保留原成员，只在被置零的位置做 BCE。Binary 以相同的 aₜ 保留上一位，否则按 B-I 密度重采样，支持 π=0.5。反向按两种原始位分别归一化后验，再用预测的原始位概率混合。Gaussian 用 aₜ=exp(−5t/T)、重构 MSE 和以预测 x₀ 参数化的高斯后验，t=1 返回预测 x₀。 |
| [训练与缓存](diffwbr/__init__.py#L407) | 只读尺寸及 B-I，按批构造稠密张量，优化去噪代理目标。离散损失的固定正例倍数记录在缓存中，预测时减去其对数。Gaussian 的保留率、误加数和空上下文以 xₜ≥0.5 的探针口径统计。 |
| [遮蔽恢复评分](diffwbr/__init__.py#L268) | Grouped 每轮把已有成员均分为最多四组，循环遮蔽并只给目标位评分。时间步使累计保留系数接近可见比例。Binary 保留可见正例、扰动其余位并强制目标为零。Gaussian 在清除目标后加噪。每个目标用一次前向的 x₀ 预测。Deletion 的对照为 natural_masked，并对未覆盖边作一次目标被删条件下的补采样。Gaussian 和 Binary 的 direct 可能利用可见成员信号。 |
| [边权构造](diffwbr/__init__.py#L599) | 每行在原边中选 k=min(K,n) 或 k=min(n,max(1,ceil(rn)))。选中边的 A 为 γ，其他边为 1。池化除以 n+(γ−1)k。单物品池化权重为 1，空行保持零。固定随机种子处理并列，改变 K 时保持选中集合嵌套。 |
| [三视图接入](models/MultiCBR.py) | `pool` 将 A 只传给 B-I 池化。扩展 `pool_and_bi` 也用未归一化 A 构建 B-I 传播图，再做对称归一化。训练 ED 先丢边，再按幸存边的权重归一化。评估继续使用对应权重，关闭增强。 |

Grouped 是受控遮蔽探测。评分缓存绑定数据、调度、扩散 checkpoint、评分种子、执行环境和程序版本，可跨 K、γ、scope 及推荐种子复用。Grouped 元数据记录实际遮蔽比例对应的时间步。B-I 重复坐标在新实验中合并后按二值图训练基线和各方法，原基线入口保留原始计数语义。训练过的捆绑行上的恢复能力只反映受控探测结果。

### 2026-12-18 工程验收

合成测试覆盖三种前向边际、反向概率、无目标泄漏、缓存拒载、两种传播范围和断点恢复。`gamma=1` 在池化、用户和捆绑表示、最终评分上的最大绝对误差均为 0。合成数据还跑通了成对对照和锁定后的独立测试。

Youshu 初筛使用 CPU，扩散和推荐各训练 2 轮，推荐种子为 0。各推荐配置均完成 32 步。固定 K=5，比例 r=0.2，γ=3。Mean 的验证 Recall@20 为 0.069283。六个加权组合中，Deletion 固定 K 最接近基线，Recall@20 为 0.068686。这一批次用于工程验收和预估耗时，正式实验使用 YAML 中的完整训练预算。 [Youshu 初筛结果](runs_diffwbr/youshu-pilot.csv)

在同样预算下，Youshu 搜索比较了 9 个 Deletion 配方。验证集首选为 Grouped、pool、K=1、γ=1.5，Recall@20 为 0.070077，NDCG@20 为 0.032388。匹配的 Popularity-K、Random-K 和固定遮蔽率自编码器的 Recall@20 分别为 0.069584、0.069373 和 0.069384。两轮初筛中，Deletion、Gaussian 和 Binary 的边分数与 B-I 物品频次的 Spearman 相关分别为 0.8644、0.9488、0.9800。完整预算下的配对比较应保留这些流行度和固定遮蔽率对照。 [Youshu 搜索](runs_diffwbr/youshu-pilot-search.csv) · [Youshu 对照](runs_diffwbr/youshu-pilot-controls.csv)

NetEase 和 iFashion 已完成三个扩散分支与两种 K 的单步验收。iFashion 的三种 `r=0.2` 配置与各自的 `K=1` 矩阵相同，因此复用对应结果。另通过独立 `train.py -m DiffWBR` 入口实跑了 iFashion 的 `r=0.3`，复用 Deletion 分数缓存。 [NetEase 和 iFashion 验收](runs_diffwbr/netease-ifashion-smoke.csv) · [iFashion 比例补跑](runs_diffwbr/ifashion-ratio/iFashion/DiffWBR-559c260304a3b01c/result.json)

本机 PyTorch 环境只提供 CPU。正式阶段从三数据集 21 个首轮推荐配置开始，使用完整训练预算，再完成验证集搜索、三个配对种子的对照以及锁定后的独立测试。以上真实数据短跑均为验证协议。

### 复核记录

早期短跑报告已保留。部分数据集报告里原有的统一方式字段只覆盖当时所跑的数据集。最早一份评分缓存缺少覆盖次数的校验摘要，复用该评分前需显式重建。已保存的推荐权重和 checkpoint 按其原有摘要核对。

复核确认三套数据的 U-B train、tune、test 互不重叠，37 个既有推荐 checkpoint 的摘要匹配。13 项自动化测试通过，合成数据跑通初筛、搜索、对照、锁定测试和汇总。更新后在 Youshu 重新运行了 Mean 和六个加权组合，每个配置只训练一步，用于工程回归。 [Youshu 复核结果](runs_diffwbr/recheck-youshu.csv)



