# DiffWBR 第一批探索性实验

计划位于 [batch01.yaml](batch01.yaml)。Youshu 和 NetEase 各有一组 Mean MultiCBR 和 36 组 DiffWBR。推荐训练沿用项目的验证协议，三个扩散方式各为每套数据提供一份评分。两个基线先运行，随后按数据集与扩散方式组织 12 个加权任务。同一评分组内按计划顺序跑完全部比例、倍数和作用位置。

## 在服务器上运行

从项目根目录使用装有项目依赖的 Python 环境。默认使用 `cuda:0` 单卡串行，可用 `--device cuda:N` 选择设备。

~~~sh
python experiments/run_experiments.py plan
python experiments/run_experiments.py check --device cuda:0
python experiments/run_experiments.py benchmark --device cuda:0 --steps 5
python experiments/run_experiments.py run --device cuda:0
~~~

`plan` 打印 74 组推荐任务和 6 个共享评分任务。`check` 使用训练时的数据加载器检查输入格式、训练集与验证集的交互重叠、负采样条件和批次数，并报告设备、可用显存及磁盘预估。

`benchmark` 用各数据集的 Gaussian `pool_and_bi` 短跑测量训练步、一次验证和完整评分，结果写到独立的 `runs/diffwbr-batch01-benchmark/`。测速使用缩短的训练预算，正式批次按原预算训练。测速预测与正式批次的数据、配置和设备匹配时会作为初始 ETA，后续由同数据集已完成任务的耗时修正。跳过测速时，进度会先显示可估算部分的耗时和缺少样本的任务数，待样本齐全后显示整批剩余时间。

`run` 会冻结实际执行清单，并校验源码、数据指纹和设备。重新执行同一条 `run` 命令即可继续同批次。需要指定服务器数据位置时，可在 `check`、`benchmark` 和 `run` 都加上 `--data-path /path/to/datasets`。`--runs-dir` 可以指定输出根目录，`--batch-id` 可以为另一次运行创建独立批次。

## 查看进度

终端显示已结束、成功、失败、待办和预计剩余时间。默认每 30 秒刷新，可通过 `--refresh-seconds` 设置刷新频率。第二个终端可以查看完整清单。

~~~sh
python experiments/run_experiments.py status
~~~

指定了 `--batch-id` 或 `--runs-dir` 时，查状态也用同样的值。测速状态通过 `status --benchmark` 查看。

## 批次文件与恢复行为

默认输出在 `experiments/runs/diffwbr-batch01/`。

| 文件 | 内容 |
|---|---|
| `plan.lock.json` | 任务编号、执行顺序、依赖、完整配置和输入指纹 |
| `state.json` | 原子更新的任务状态与尝试记录 |
| `progress.txt` | 总进度、待跑清单和 ETA |
| `summary.txt`、`summary.csv` | 推荐配置、状态、验证指标、提升、尝试次数和结果路径 |
| `runner.log` | 调度器的批次级日志 |
| `jobs/<任务编号>/` | 配置、逐次日志与结果、推荐权重和 checkpoint |
| `cache/` | 共享扩散 checkpoint 和评分缓存 |
| `analysis.md` | 批次结束后生成的验证集探索性分析 |

每个任务首次运行后最多重试三次。失败用完机会后继续其他独立任务，共享评分失败时标记对应推荐任务为前置失败。基线失败时对应数据集的原始指标仍会汇总，相对于基线的提升留空。中断的尝试保留日志并优先从最近一个已提交的 epoch 恢复。批次锁和独立的任务进程协调恢复，已完成任务复核产物后跳过。批次全部完成时以退出码 0 结束，含重试用尽或前置失败项时以退出码 1 结束，主动中断时以退出码 130 结束。

CSV 中的训练耗时单位为秒，峰值显存单位为字节，提升列以各数据集本批 Mean 为基线，单位为百分比。指标保留原始精度，TXT 和分析报告按至少六位小数展示。批次只进行验证集选模，正式测试按另行确认的评价计划执行。
