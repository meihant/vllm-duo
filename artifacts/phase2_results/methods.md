## 5　实验设置、复核与文件

- 2026-12-12 至 13 日（上海）。NVIDIA RTX PRO 6000 Blackwell Server Edition，97,887 MiB，驱动 620.70.06，vLLM 0.12.0，Torch 2.9.0+cu128。复用上一轮 Canary 771b953b4ee3 与双模型扩展 5807d0b85c18 的适配版，未改生产路径。本地工作目录基准 4556214154ac，原有未提交改动保持不动。server.txt、models.txt 为上轮部署信息和模型摘要，本轮每轮另存 config.json。
- Qwen3-0.6B / 8B，BF16 权重，原 native_three_margin.pt，top-100 logits、隐藏态与 embedding 输入的二分类头，sigmoid ≥ 0.2 选 8B。router_seed 17，模型与采样 seed 42，贪心、top_p 1、top_k −1、重复惩罚 1.15，thinking 开启。固定原 256 题和提交顺序，EOS 或总长 8192 截止。沿用上一轮 Canary 的 final_section、last_box、short_answer 评分。每题答案、预测、输出长度、哈希和正确性存于 questions.jsonl。
- 单进程同步 FCFS，512 为引擎上限，256 题一次提交，实际驻留不超过 256。每步 32,768 位置，APC 和 chunked prefill 关闭。图模式 FULL_AND_PIECEWISE，逐批模式见详细数据。flush 阈值 1,024，原有跨轮等待、宽限和空步排空规则不变。所有长跑独立进程，同样预热 256 题各 64 token 后排空。计时从提交到最终同步，排除初始化、预热、打分与落盘。回放仅在读回边界改写决定，按 A 原长度停止。
- code/diagnostic.py 的观察开关只用于短测。cases 中保存首个事件及前序批，diffs 中保存相关行的 top-2、score、margin、token、前缀哈希及 KV 和页摘要。i 是从 0 开始的题序，idx 为从 1 开始的输出序号，pos 是半开区间。初始短测的 sample 是未覆盖的采样候选，commit 为空表示该步暂缓到 large。history.json 是由原 F.1 与 F.2 离线重算的逐题差异。固定前缀对照使用 F.1 前缀，性能回放使用 A.1。
- runs.csv 的 phase 标识上轮或本轮，kind 区分自然、回放、诊断短跑与 profiling。短测的同进程重复数在 repeats 中。整轮哈希按题序连接每个逐题 SHA-256 的二进制值再计算 SHA-256。plan_hash 按顺序覆盖全程 step、模型、非 padding 输入数和每行请求索引、旧游标与 query 长度。按原请求对实际输入区间求并集，T、U、R 在 result.json 表示总位置、唯一位置和重复位置。时间表中的 T 单独指代墙钟时间。
- windows_raw.csv 保留每轮实际输出边界。windows.csv 含 ms/千 token 的各项时间、次数、字节和批大小分布。CUPTI 在最接近目标的完整调度步边界采样，首段随提交开始，尾段随最后一题完成结束。仅在窗口边界做全局同步。driver、memcpy、memset、并发 kernel 的原始记录留在服务器 phase2/runs 目录。无 trace 参照取三轮同模型同窗口中位，扰动为 profiler T 除以相应参照再减一。
- **时间线**。profile 目录下 account.json 的 longest 保留每类最长十段与相邻 kernel，kinds 为同质与混合批分项，classification_checks 记录归类检查异常。timeline.csv.gz 按窗口相对纳秒排列 CPU 范围、驱动提交、设备传输和每批 kernel 起止范围。kernel_envelope 包含间隙，busy_ns 才是归属于该步的内核并集。传输按最近在前标记的 step 粗归属，整窗传输直接按真实时间区间求并。CPU 范围嵌套时只计最内层与 G 相交的部分，unmarked 表示未由这些范围覆盖。edges.csv.gz 是跨调度步边界。transitions.csv 的 gap_types 统计全部正间隙，含同一步内的间隙，cross_step 仅计真实跨步边界。标记 kernel 单列，多流重叠不重复加到总时长。
- **代码与命令**。runtime.patch 是上轮相对历史扩展的适配，phase2.patch 列出这轮对上轮执行脚本和 runtime 的增量。新增文件含在 code 中，包内 runtime 是可执行的完整副本。可在本机解压后从结果目录运行 `python3 code/report.py` 核对可携带数据并重新生成表格和报告，不需要 GPU。生成新的 GPU 数据时，在同布局的独立 Canary 环境把 code、runtime、prior、watch.py、sample.jsonl 放到新的 phase2 目录，并保留原 checkpoints、权重与环境。切勿在包含旧 runs 的目录期望自动重复执行，脚本跳过有 result.json 的组。未包含模型权重、凭据或原始大体积 profiler 文件。

```bash
cd /root/autodl-tmp/canary-src
bash phase2/code/reproduce.sh
# 对原实验中的固定轨迹组单独补跑一个新标签
bash phase2/code/reproduce.sh F.replay.new
```

完整命令文件按本轮已经选定的对照执行。在其他设备或版本上应重新依据首个分歧和窗口差值判断验证方向。服务器的 code/bundle.py 导出精简指标到 export，保留原始二进制和完整逐步轨迹在服务器。
