## 4　运行环境与代码定位

- 单卡 NVIDIA RTX PRO 6000 Blackwell Server Edition，97,887 MiB，A.1 启动前报告空闲 97,309 MiB，驱动 620.70.06。Python 3.12.3，vLLM 0.12.0，PyTorch 2.9.0+cu128，Triton 3.5.0。配置、GPU 空闲量、导入路径、版本见各轮 config.json。模型文件摘要见 provenance/models.txt。
- 本地工作区 4556214154ac，历史双模型扩展 5807d0b85c18，Canary 771b953b4ee3。保留本地已有改动，provenance/local.txt 仅列差异统计和文件名。实验按生成历史数据的部署版本运行。vLLM 核心来自服务器 /root/autodl-tmp/vllm-dual-model/vllm，扩展来自单独的 kv_lab/runtime/vllm_dual。runtime.patch 相对 5807d0b85c18，含前一轮已有的原生头适配、空步强制排空修复，以及本轮固定 flush 阈值与 FP8 字节计算。新插桩和准入开关只在实验入口安装。
- 历史命令入口为 `bash gpu256/run.sh <标签> large native_margin`，展开见 provenance/run.sh。run.py 调用 probe.measure，natural 记录实际 runner 位置、抢占 ID 数、末次调用索引、有效输出及墙钟，历史能耗用 NVML 总能量差。历史 256 token 短程 profiler 未参与本轮统计。previous_A.json 和 previous_P.json 是历史摘要。两份首轮 comparison.json 对照历史输出，分别有 256 条 token 序列完全相同。
- 固定 seed 42 抽样的 MMLU-Pro 256 题，provenance/indices.json、sample.jsonl 保留顺序、题面与参考答案。按用户单轮模板加思考和 generation prompt，共 56,889 个输入 token。一次 generate 全部提交。温度 0，top_p 1，top_k −1，repetition_penalty 1.15，seed 42，遇 EOS 或达到 8,192 减 prompt 长度停止。历史速度脚本没有统一打分，本轮统一使用 Canary final_section、last_box 和 short_answer 抽取最终答案并严格比对选项，未能抽取记错。回放和压力组覆盖自然停止规则，分别强制原长度和 700 个 token。
- FCFS，同步单进程，禁用 chunked prefill、APC 和推测解码，图模式 FULL_AND_PIECEWISE。引擎上限 512，实际提交最多同时驻留 256，C 仅将调度器驻留上限改为 128。batch 位置预算 32,768。checkpoint 为 native_three_margin.pt，native_margin 的 learned 路由，阈值 0.2，router_seed 17。每轮独立进程，预热同一批 256 题各 64 token 并排空，之后在一次 generate 前后同步，计时排除加载、预热、评分和落盘。计数 hook 在 CPU 收集每批调度区间，正式轮禁用详单及 CUPTI。功耗每 200 ms 采样，实际时间戳线性插值到起止点后梯形积分。有效吞吐只计最终输出。

### 执行与回收路径

1. code/experiment.py 创建 LLM，runtime/vllm_dual/scheduler.py 的 DualScheduler.schedule 调 V1 Scheduler.schedule。vllm/v1/core/kv_cache_manager.py 的 allocate_slots 在第 284 行检查真实新增块是否超过空闲量。RUNNING 失败时 vllm/v1/core/sched/scheduler.py 第 348 行 FCFS 取队尾。DualScheduler._preempt_request 先释放 large 和 pending，基类第 749 行开始释放 small、清游标、放回等待队首。worker.py 的 DualWorker.execute_model 清理对应 private runner 状态，提交索引保留。恢复时重新申请并补齐已提交历史。
2. small 排定后在 DualScheduler.schedule 约第 193–232 行按 learned 路由原有规则预留 large。DualWorker.execute_model 在 small 前向后调用 NativeMargin.decide。_sample_or_defer 对 8B 位置暂不提交，worker 和调度器通过 update_from_output 维护 (rid, output_index) 队列。_schedule_large_flush 按队列顺序最多取 32,768 个真实位置。_flush_large 执行 lazy catch-up 并采样，完成后只提交一次。
3. 上轮未排空、总积压达到 1,024、全部 running 等待大模型且没有可入场空间或等待队列为空，都会触发 flush。最老项跨一个 small 轮后通常 flush，V4 对同质后续批次（同为单位置或同为多位置且非首次）给队首一次宽限。若 small 空步仍有 pending，下一轮强制排空。1,024 来自 2 × 512，与 C 的驻留限制解耦。
4. V1 _free_request 先释放 small，finished.jsonl 此时可见 large 残留。普通位置在 DualScheduler.update_from_output 中释放 large，大模型 flush 完成或取消则通过下一次 finished_req_ids 清理。以 drain 完成后的两侧状态、页表和可用块判断泄漏。A 的 286 次抢占实际释放等于持有，无共享或在途块。检测中未见抢占后失效 flush、再次入场前有效游标残留、重复提交或最终泄漏。
5. stress.diag 使用 529 / 559 个可用块，32 题各 700 token。共 38 次抢占、23 个受害请求，6 次短间隔再抢。全部抢占中 2 次受害者有 pending，另观测到 865 次非首次的 8B 跨页补算。另在真实等待 8B 时取消一条，cancel.json 记录取消瞬间两个 pending 键仍在，后续清理后全部消失，其余 5 条各完成 96 个 token。未发现需要新设 A-fix 的确定性故障。这里的证据限于当前同步、无 APC 的运行路径。

### 变体选择

code/hooks.py 的 Meter.admit 只在 WAITING 或 PREEMPTED 首次尝试进入时检查。调度步首次准入对 running（含 pending）按两池真实 coordinator 计算缺口，后续按候选增量维护。small 立即从当前 free 扣，large 尚未执行的预留累入 owed。每条请求的软余量向上取整到 16 个位置，实际不占页。无 running 且仅软余量阻塞时允许物理上可放入的单请求执行。连续 8 个调度步无进展即报告。新逻辑不额外为未命中路由的请求分配 large。当前实现针对无 APC、全注意力、无外部共享、同步的配置。迁移到其他配置需要重新验证物理增量与 pending 归属。

A 为 off，C 为限并发，D0、D、E 分别为 full+0/128/256，R256 仅恢复时加 256。G 仅扩容，F 仅换 KV 精度。P+ 与 P8 为纯 8B 对照。首轮 E 快于 D，选择 R256。对计划中定性条件采用筛查规则，D/E 需同时重复至少 24 次才加测 512，实际 17/3。两组没有同时降低平均驻留超过 10% 且减速，未加测 64。C 首轮提速低于 5%，未扩展 160 和 192。筛查决定保存在 decisions.jsonl，首轮最快的原预算 BF16 调度组 C 与基线交替复测。G、F 及对应对照同样三轮。降重算过半且仍慢于 P 的调度组中选择最快的 R256 做长输出 profiling。

## 5　复现和文件索引

在与原服务器相同的 Canary 工作目录、权重、vLLM 和 Python 环境下使用。脚本中的绝对路径按该机布局设置。将压缩包解到单独目录，首次完整重跑时仅将 code、runtime、provenance 三个目录放到一个新建的 kv_lab 下。不要覆盖现有结果。若保留已有 runs，result.json 存在的组会自动跳过。要单独回放，需保留 A.1 并先将 tokens.jsonl.gz 解压到同目录的 tokens.jsonl。

```bash
cd /root/autodl-tmp/canary-src
bash kv_lab/code/reproduce.sh
# 单独重跑一个新标签的例子
bash kv_lab/code/reproduce.sh D.new
# 在含原始逐题输出的服务器目录校验并生成精简导出
cd kv_lab
/root/autodl-tmp/envs/vllm-dual-py312/bin/python code/bundle.py
```

- code/reproduce.sh 准备监测和 CUPTI，然后调用 matrix.py。code/env.sh 独占锁串行运行，code/prepare.sh 只记录如何从上一版服务器适配生成隔离 runtime，包内已有成品，无需再次执行。本次额外的 G.replay 与 F.replay 在主矩阵后串行执行，随后补跑修正同步计时的 .profile_sync。复现脚本仅安排有效的 .profile_sync，旧 .profile 的原始结果供审计。
- 每轮目录含 config.json、result.json、questions.jsonl、evictions.jsonl、steps.csv.gz、power.csv.gz、window.json。逐题 index 从 0 开始，动作序号与分歧位置从 1 开始。comparison.json 比较逐题 token 和动作 SHA-256 以及正确性。纯 8B 的动作均为 1，动作串哈希变化只反映长度变化。delays.jsonl 保存准入等待段，blocks 为被拒尝试次数，wait_steps 为调度步跨度。
- 详细诊断另存 failures.jsonl、finished.jsonl、audit.json、first_window.jsonl、top5.jsonl.gz。code/timeline.py 将重算最多的 5 题的分配失败、释放、恢复、执行区间及清理按 step 与 rid 关联，另存 timeline.jsonl.gz。没有抢占时首抢窗口为空。A、C 和压力组附 intervals.csv.gz，所有详细组附 union_check.json。A.1 的 tokens.jsonl.gz 含重放所需 token 及 00/01 十六进制动作串。其余完整轨迹和原始 CUPTI 文件保留在服务器。
- 根目录 runs.csv 每轮一行，mode 区分正式、诊断、回放、压力与 profiling。lengths.jsonl 和 cpu.txt 为容量预估输入及输出。code/verify.py 在服务器原始结果上核对逐题首次分歧。解压成品后在结果目录用 `python3 code/report.py` 可重新校验汇总量、功耗积分和事件，生成 runs.csv 及报告。
