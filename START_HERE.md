# Qwen3 双模型路由｜源码与实验交接

2026-12-14 · vLLM-Duo · 单卡 RTX PRO 6000 Blackwell 96 GB · MMLU-Pro 256 题

**从这里开始**　要看最新性能结论，请打开[第二阶段报告](artifacts/phase2_results/report.md)。要排查 286 次抢占，请打开[第一阶段报告](artifacts/kv_preemption_results/report.md)。要继续开发，请先确认下表中的代码入口。两个阶段各自保存了实验时的运行时代码。根目录的开发版本已集成远端新增的路由接口。

## 1　代码怎么选

| 目标 | 入口 | 需要知道的差异 |
|---|---|---|
| 继续开发仓库里的双模型功能 | [vllm_dual](vllm_dual/) · [基准](benchmarks/benchmark_grpo_router.py) · [测试](tests/dual_model/) | 命令行支持 GRPO V1、V2、V3。见[使用指南](docs/benchmarking/grpo-router.md) |
| 复核 Canary 初始速度与利用率 | [64 / 256 题对比](artifacts/mmlu-pro-native-margin-speed/README.md) · [GPU 曲线](artifacts/mmlu-pro-native-margin-speed/gpu-256.md) | 保留自然停止、定长生成两类测试和原始图表 |
| 研究 KV 抢占与准入控制 | [第一阶段计划](kv_preemption_plan.md) · [实验入口](artifacts/kv_preemption_results/code/experiment.py) · [准入与回放](artifacts/kv_preemption_results/code/hooks.py) | 原预算、限并发、恢复保护、扩容、FP8 等组。40 轮记录见 [runs.csv](artifacts/kv_preemption_results/runs.csv) |
| 重做最新 FP8 诊断和耗时归因 | [第二阶段计划](dual_router_phase2.md) · [执行入口](artifacts/phase2_results/code/experiment.py) · [实验运行时](artifacts/phase2_results/runtime/vllm_dual/) | 第二阶段新增 23 条运行记录，另引用 12 条历史记录。按 [runs.csv](artifacts/phase2_results/runs.csv) 的 phase 和 kind 分组 |

本分支基于 `meihant/vllm-duo` 的 `main` 提交 `8dbfc39`，合入原工作区（基准 `4556214`）中的 Margin 路由、Triton 内核、KV 抢占处理和基准测试。根目录的 [JSON 配置](examples/routers/) 和 [路由加载器](vllm_dual/routers.py) 支持 Canary、Comb-Jellies 和 GRPO。单独的 [Margin 基准](benchmarks/benchmark_margin_zero.py) 使用小模型前两名的概率差，不加载 Canary 权重。下方吞吐数据来自各自保留的运行时，合并后的开发版本尚未重跑 GPU 实验。

两轮实验复用 `5807d0b85c18` 的双模型扩展及 [Canary 771b953](https://github.com/meihant/canary_pub/tree/771b953b4ee35eefbfe40a6785c3df7b0c024d29)。[runtime.patch](artifacts/phase2_results/runtime.patch) 记录第一轮适配，[phase2.patch](artifacts/phase2_results/phase2.patch) 记录第二轮对已有文件的增量，新增脚本直接放在各自的 code 目录。**复现实验应使用对应目录自带的 runtime**。不要用根目录同名包覆盖它。

### 从源码追踪一次请求

1. [调度器](artifacts/phase2_results/runtime/vllm_dual/scheduler.py) 管理独立 KV 池、抢占和待处理的 8B 请求。若 small 本轮没有可执行位置而队列中仍有 8B 请求，下一步强制排空，避免原有的无进展循环。
2. [Worker](artifacts/phase2_results/runtime/vllm_dual/worker.py) 先执行 0.6B，再调用 [NativeMargin](artifacts/phase2_results/runtime/vllm_dual/native.py)。该路由头使用隐藏状态、top-100 logits 和候选词嵌入，sigmoid 分数达到 0.2 时选择 8B。8B 按需补齐尚未计算的历史。
3. [诊断探针](artifacts/phase2_results/code/diagnostic.py) 记录前缀、位置、页表、实际写入的 KV 摘要、候选和动作。[窗口采集](artifacts/phase2_results/code/profile_long.py) 与[耗时核算](artifacts/phase2_results/code/account.py) 分开执行。正式吞吐轮关闭详细采集。

## 2　实验结果应该怎么读

两轮使用相同的 [256 道题及顺序](artifacts/phase2_results/sample.jsonl)，输入共 56,889 个 token，开启 thinking，greedy，seed 42，重复惩罚 1.15，上下文上限 8,192。一次提交 256 题，实际驻留数随完成和抢占变化。权重均为 BF16，下面的精度指 KV 缓存。

### 自然生成

| 配置 | 三轮中位 tok/s | 三轮答对数（满分 256） | 说明 |
|---|---:|---:|---|
| A 双模型 BF16 | 1,561 | 150 / 150 / 150 | 每轮 286 次抢占 |
| P 纯 8B BF16 | 2,288 | 182 / 182 / 182 | 这批题上正确数最高 |
| F 双模型 FP8 | 2,548 | 169 / 152 / 157 | 零抢占，跨进程输出不稳定 |
| P8 纯 8B FP8 | 3,106 | 163 / 163 / 163 | 这批题上吞吐最高 |
| M 小模型 FP8、大模型 BF16 | 1,754 | 153 / 153 / 153 | 逐题哈希一致。长跑还将 small 限到 14,042 块，每轮 293 次抢占 |

**复现性**　两次独立冷启动的首个可见数值差异出现在第 6 个调度步的第一次 8B 前向，下一步才出现首次路由翻转。固定批计划、前缀和动作后，首次 8B 子批的 KV 写入从第 9 层开始有字节差异。各层 Q/K/V scale 均为 1。这个观察将排查范围缩小到 8B 执行路径，具体算子仍未确认。详见[分歧现场](artifacts/phase2_results/cases/)和[逐行对照](artifacts/phase2_results/diffs/)。

### 固定轨迹与 GPU 耗时

固定回放使用 A 的 [771,875 个输出 token 和逐题动作](artifacts/phase2_results/prior/A.1/tokens.jsonl.gz)。模型、路由与采样仍执行，提交值按录制结果覆盖。回放用于比较执行成本，正确数继承 A，不能据此评估质量。

- **抢占**　A 的 286 次抢占均由 small 解码时耗尽触发，涉及 55 个请求，重复 231 次。仅保护恢复的 R256 在固定轨迹下将 8B 重算从 427,980 降至 82,357，单轮吞吐提高约 0.50%。
- **容量**　首轮 A-r → F-cap → F-r 的墙钟为 490.31 → 409.74 → 293.43 秒。先保持可用页数换 FP8，再放开容量。后一步节省 116.31 秒，占这条变更路径总收益的 59.08%。
- **剩余差距**　同轨迹零抢占下，双模型与纯 8B 的 FP8 回放中位吞吐分别为 2,573 和 3,018 tok/s。逐轮配对后，双模型每千 token 多用 57.79 ms。早、中、尾三个观测窗口中，额外 GPU 空档占额外时间的 71%、73%、93%。这些比例只适用于相应窗口。
- **上限验证**　跨步空档累计最长的是 8B → 0.6B。借用未来批计划提前准备元数据，在相邻对照中只节省 0.74 秒，约 0.24%，小于轮间波动。初次验证发现跨进程物理页号不同，修正后从当轮页表解析实际 slot。失败轮已排除。建议下一步拆分调度和 runner 状态更新耗时。

[窗口核算](artifacts/phase2_results/windows.csv) · [切换边界](artifacts/phase2_results/transitions.csv) · [方法与限制](artifacts/phase2_results/methods.md) · [第一轮首次抢占快照](artifacts/kv_preemption_results/runs/A.diag/first_window.jsonl)

## 3　离线复核，不需要 GPU

在本分支的项目根目录执行。校验工具只用 Python 标准库。它先核对两阶段 667 个实验文件的 SHA-256，再在临时目录重建两轮报告和汇总表，与原件逐字节比较。原始目录不变。

```bash
python3 snapshot/verify.py --reports
```

如只需检查文件完整性，去掉 `--reports`。[校验清单](snapshot/SHA256SUMS) 仅覆盖下述两轮实验目录。两个阶段原结果包的内容已平铺到各自的 artifacts 子目录。

## 4　重新运行 GPU 实验

依赖原有 Linux / CUDA 环境、Qwen3-0.6B 与 Qwen3-8B 权重、Canary 代码和 `checkpoints/native_three_margin.pt`。常规 GRPO 命令另用 `grpo_switch_policy_2600.pt`。两种 checkpoint 用途不同。核对[模型文件摘要](artifacts/phase2_results/models.txt)和[实验环境记录](artifacts/phase2_results/server.txt)。实验机器使用 Python 3.12.3、vLLM 0.12.0、Torch 2.9.0+cu128、Triton 3.5.0、TRITON_ATTN。若从无 Git 元数据的快照构建，setup.py 支持设置 `VLLM_VERSION_OVERRIDE=0.12.0`。

以下示例从本分支的项目根目录执行，目标是已备好上述依赖的独立 Canary 环境。脚本依赖原机器的绝对路径。新建目录可避免误用已有 result.json 导致跳过实验。若目录已存在，示例会停止，不会覆盖旧记录。两阶段共用显卡，应串行运行。

```bash
# 第二阶段。只复制输入、代码和运行时
(
  set -eu
  base=/root/autodl-tmp/canary-src
  src="$PWD/artifacts/phase2_results"
  mkdir "$base/phase2"
  cp -R "$src/code" "$src/runtime" "$src/prior" "$src/watch.py" "$src/sample.jsonl" "$base/phase2/"
  cd "$base"
  bash phase2/code/reproduce.sh
)
```

若只需两次短诊断，将最后一条命令改为 `bash phase2/code/reproduce.sh F.short.same1 F.short.2`。第一阶段也可单独复现。

```bash
(
  set -eu
  base=/root/autodl-tmp/canary-src
  src="$PWD/artifacts/kv_preemption_results"
  mkdir "$base/kv_lab"
  cp -R "$src/code" "$src/runtime" "$src/provenance" "$base/kv_lab/"
  cd "$base"
  bash kv_lab/code/reproduce.sh
)
```

建议两阶段分别使用独立的 Canary 工作目录。第二阶段脚本会将历史轨迹还原到 kv_lab，并检查已有文件内容。新跑的第一阶段记录可能因机器和耗时差异与归档内容不一致。

本分支提供源码、实验适配、题目和轨迹、报告、诊断与汇总。实验所需的 Qwen3 和 Canary 权重需另行准备。历史 GRPO 权重沿用上游 Git LFS 配置。此次没有新增权重、编译产物、重复压缩包或服务器端 CUPTI 大型原始文件。
