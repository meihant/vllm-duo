# RTX PRO 6000 单卡 Duo 实验

2026 年 12 月 26 日至 27 日，单卡完成 167 次独立运行，共 216 条测量。部分进程在同一次预热后分别测定长和自然停止。主表使用同一批 256 道 MMLU-Pro 题、64 GiB KV、BF16 和原始路由阈值 0.2。

**小模型历史复用通过了 2% 的合入门槛。** 相对冻结基线 A，单开 B 的配对速度提升中位数为 2.37%，双开 D 为 3.04%。C 在 B 之上只增加 0.58%，独立贡献尚不足以支持单独合入。A、B、C、D 在两种模式的四轮主测中各自按模式逐题输出一致。

阅读[自动生成的报告](report.md)时请留意以下限制。

- A 是开发集选出的静态配置。正式集上 A 对 U 三轮均落后，配对速度变化为 −4.41%。报告开头的推荐配置只代表开发集选择。旧环境用 B512，本轮按请求数把 U 限制在 B256，并用 W1 近似旧策略。
- 在正式集上，双开 D 相对调优纯 8B 的配对完成速度低 10.28%，准确率低 8.98 个百分点。
- E 相对 H 的变化为 −0.07%，落在噪声范围内。诊断轮中未命中成本桶时沿用静态规则。F 只测了只读预计算窗口，G 未通过性能筛查。
- 四组固定回放在覆盖前的首次分歧都出现在题目 8610 的输出索引 3430。回放只作诊断，判分和正确性采用自然生成。
- [检查记录](checks/)含 29 项测试、4 项开关组合测试和离线自检。原仓库的四项 M6 历史结果测试因缺少固定文件未运行。

## 数据与校验

[任务书](RTX_PRO_6000_Duo_Codex.md) · [调参](tuning.csv) · [每轮测量](runs.csv) · [配对](paired.csv) · [诊断](diagnostics.csv) · [主锁](frozen.json) · [原型锁](p1_frozen.json) · [运行清单](manifest.json)

在仓库根目录运行以下命令即可校验数据，无需 GPU 或模型。

```bash
D=artifacts/rtx-pro-6000-duo-20261226
python3 "$D/verify.py"
```

[runs.tar.xz](runs.tar.xz) 保留了 167 个 attempt 的配置、启动命令、日志、诊断、结果和逐题数据。可直接按 [runs.csv](runs.csv) 的 path 列查找。

```bash
tar -xOf "$D/runs.tar.xz" runs/main/D/1/attempt-001/result.json
tar -xOf "$D/runs.tar.xz" runs/main/D/1/attempt-001/natural.jsonl | head -n 1
```

[pack.py](pack.py) 导出前校验各 DONE 中的原始文件哈希，将逐题文件从 gzip 解压为 JSONL，再按输出摘要排序并整体压缩。包内 outputs.json 保存原始文件名、gzip 时间戳和解压后内容哈希。DONE 保留原来 gzip 文件的哈希。校验脚本还会核对题目顺序、输出 token、动作与游标摘要、准确率和每轮汇总。请把归档作为只读快照，避免直接在解压目录续跑。

## 复现实验

- [驱动](driver/)保留了服务器实测版本。Duo 基线为 `1b29066699eda5e63bf392a05fec86d7092e8af1`，本分支的源码已应用 [duo.patch](duo.patch)。实验开关默认关闭。
- 另建空的运行目录，将 driver 下的文件、splits 目录和 weights.sha256 拷入根目录，将 duo.patch 和 checks/verify_switches.sh 拷入 changes 目录。用 `git archive 1b29066 vllm vllm_dual tests/dual_model examples/routers artifacts/phase2_results/sample.jsonl` 导出到 base 目录，复制为 exp 后仅在 exp 内执行 `patch -p1 < ../changes/duo.patch`。
- 在运行目录的 canary 下放置 [Canary 的实测提交](https://github.com/meihant/Canary/tree/ed15dc2eebe5b14a83eb62a2bc7b7e4d8b2f5258) 对应的推理和评分依赖。具体文件清单见 manifest.json。两套 vllm 均需要同版本原生扩展、版本文件和 vllm_flash_attn。模型、第三方依赖和编译产物由运行环境提供，权重相对路径与 SHA-256 见 [weights.sha256](weights.sha256)。
- 使用 Linux 和 Python 3.12。按实际环境调整 env.sh 中的解释器、GPU UUID 和可见设备，确认 sitecustomize.py 不会导入其他旧版源码。自定义环境会产生新的运行清单。使用已保存的 splits 即可，无需重跑 prep.py。
- 在空运行目录执行 `source env.sh`、`python init.py`、`bash tests.sh`（需要 pytest）和 `bash run_all.sh --dry-run`。确认无误后执行 `bash resume.sh`。使用 `bash status.sh` 查看进度，使用 `bash stop.sh` 停止。历史的 selfcheck.py 依赖原服务器上单独的预检目录，可用本目录的 verify.py 检查归档。
