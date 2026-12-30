#!/usr/bin/env python3
"""Qwen3 双模型 KV 压力回放，纯 Python 3.9+，只依赖标准库。

python3 benchmarks/kv_pressure.py --demo
python3 benchmarks/kv_pressure.py lengths.jsonl --caps 256,192,144,128,96 --guards 128,256,512
python3 benchmarks/kv_pressure.py lengths.jsonl --dual-blocks 14335 --pure-blocks 25485 --budget 8192

每行一条请求，按实际提交顺序排列。长度为正整数，包括模板和实际产生的 EOS。
{"prompt_len": 224, "output_len": 1510, "last_large": 1507}
可选 last_large 为最后一次由 8B 决定的输出序号，从 1 开始，0 表示从未调用。
用同一份长度序列做反事实比较。纯 8B 行也使用该序列，不会改用别的模型输出。
--dual-blocks 是两池中较小的可用块数，--pure-blocks 为纯 8B 可用块数，均已扣除保留块。
默认假设 56 GiB KV，16 位，双池 24.5/31.5 GiB，纯模型 56 GiB，每池留一个空块。

模拟一条同步的 FCFS 队列，所有请求在开始时到达。每条请求每步至多生成一个 token。
两套 KV 用同一已计算长度近似。等容量、small 始终领先、无前缀共享时，small 约束主导。
不模拟异步 flush、真实路由时序、前缀复用、滑窗、投机解码、GPU 时延或数值差异。
重算列是单个完整前缀的丢弃位置数，不能作为真实 8B 重算数或再乘二当作实测。
steps 包括 prefill 和 decode 调度轮次，各轮的代价可以相差很大。
"""
import argparse
from collections import Counter, deque
import json
import math
import random
import sys


def read_lengths(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                p, o = row["prompt_len"], row["output_len"]
                last = row.get("last_large")
                if not all(type(v) is int and v > 0 for v in (p, o)):
                    raise ValueError("prompt_len、output_len 应为正整数")
                if last is not None and (type(last) is not int or not 0 <= last <= o):
                    raise ValueError("last_large 应为 0 到 output_len 的整数")
            except (TypeError, ValueError, KeyError) as e:
                raise ValueError(f"{path} 第 {line_no} 行格式错误，{e}") from e
            rows.append((p, o, last))
    if not rows:
        raise ValueError("没有找到请求")
    return rows


def synthetic(sigma):
    # 示例用于隔离容量效应。长度分布并非从 MMLU-Pro 估计。
    rng = random.Random(42)
    mu = math.log(3072) - sigma**2 / 2
    return [(224, min(8192-224, max(1, round(rng.lognormvariate(mu, sigma)))), None)
            for _ in range(256)]


def replay(rows, cap, blocks, page=16, budget=8192, guard=None):
    """guard=None 准入时只检查本轮 chunk。guard>=0 检查完整已有前缀和增长余量。"""
    n = len(rows)
    if min(n, cap, blocks, page, budget) <= 0 or (guard is not None and guard < 0):
        raise ValueError("请输入正的运行参数和非负的增长余量")
    # 首个输出来自 prompt 的最后一个位置。最后一个输出本身无需再写入 KV。
    end = [p + o - 1 for p, o, _ in rows]
    if max(end) > blocks * page:
        raise ValueError(f"单条最长前缀 {max(end)} 已超过该池容量 {blocks*page}")
    todo = deque(range(n))
    active = []
    kv = [0] * n
    target = [p for p, _, _ in rows]  # 已知历史，每次完成采样后增加 1
    victims = Counter()
    last_eviction = {}
    quick_repeats = 0
    step = used = peak = lost = work = done = 0
    first = None
    reserve_pages = ((guard or 0) + page - 1) // page
    while todo or active:
        step += 1
        budget_left = budget
        evicted = False
        idx = 0
        # 先推进已入场请求，增长失败时逐个驱逐队尾，并放回等待队首。
        while idx < len(active) and budget_left:
            r = active[idx]
            start = kv[r]
            stop = min(target[r], start + budget_left)
            delta = (stop + page - 1) // page - (start + page - 1) // page
            while used + delta > blocks:
                if first is None:
                    first = (step, len(active), used, delta)
                evicted = True
                v = active.pop()
                used -= (kv[v] + page - 1) // page
                lost += kv[v]
                kv[v] = 0
                # 两次驱逐之间已提交的新 token 数，预填充未完成时为 0。
                if v in last_eviction and target[v] - last_eviction[v] < page:
                    quick_repeats += 1
                last_eviction[v] = target[v]
                victims[v] += 1
                todo.appendleft(v)
                if v == r:
                    break
            if idx == len(active):
                break
            kv[r] = stop
            used += delta
            budget_left -= stop - start
            idx += 1
        # 抢占轮跳过准入。余量只限制准入和恢复，不限制已在跑的请求。
        while not evicted and todo and len(active) < cap and budget_left:
            r = todo[0]
            stop = min(target[r], budget_left)
            chunk = (stop + page - 1) // page
            if used + chunk > blocks:
                break
            if guard is not None and active:
                # 有剩余 token 预算时，排在前面的部分 prefill 已完成。
                full = (target[r] + page - 1) // page
                wanted = used + full + (len(active) + 1) * reserve_pages
                if wanted > blocks:
                    break
            kv[r] = stop
            used += chunk
            budget_left -= stop
            active.append(todo.popleft())
        work += budget - budget_left
        peak = max(peak, used)
        assert 0 <= used <= blocks
        keep = []
        for r in active:
            if kv[r] == end[r]:
                used -= (kv[r] + page - 1) // page
                done += 1
            else:
                if kv[r] == target[r]:
                    target[r] += 1
                keep.append(r)
        active = keep
    assert done == n and not used and work == sum(end) + lost
    return dict(events=sum(victims.values()), unique=len(victims), worst=max(victims.values(), default=0),
                quick=quick_repeats, lost=lost, peak=peak, steps=step, first=first)


def csv_ints(s, low):
    nums = list(dict.fromkeys(int(x.strip()) for x in s.split(",")))
    if not nums or min(nums) < low:
        raise ValueError(f"数值不能小于 {low}")
    return nums


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", nargs="?", help="真实长度 JSONL")
    parser.add_argument("--demo", action="store_true", help="生成合成长度进行回放")
    parser.add_argument("--sigma", type=float, default=0.6, help="合成输出长度的对数标准差")
    parser.add_argument("--caps", default="256,192,128,96", help="并发上限列表，首项用于对照")
    parser.add_argument("--guards", default="0,256", help="首个 cap 下逐请求预留的 token 数")
    parser.add_argument("--budget", type=int, default=8192, help="每轮位置上限")
    parser.add_argument("--block-size", type=int, default=16, help="每块 token 数")
    parser.add_argument("--dual-blocks", type=int, help="双池较小者的实际可用块数")
    parser.add_argument("--pure-blocks", type=int, help="纯 8B 实际可用块数")
    args = parser.parse_args()
    if bool(args.file) == args.demo:
        parser.error("请选择长度文件或 --demo 中的一种")
    if not 0 <= args.sigma <= 5 or min(args.budget, args.block_size) < 1:
        parser.error("sigma 应在 0 到 5 之间，budget 和 block-size 应为正数")
    rows = synthetic(args.sigma) if args.demo else read_lengths(args.file)
    caps, guards = csv_ints(args.caps, 1), csv_ints(args.guards, 0)
    b = args.block_size
    dual, pure = args.dual_blocks, args.pure_blocks
    if dual is None:
        dual = (56 * 1024**2) // (256 * b) - 1
    if pure is None:
        pure = (56 * 1024**2) // (144 * b) - 1
    for blocks in (dual, pure):
        if blocks < 1:
            parser.error("实际可用块数应为正数")
    print(f"来源 {('合成示例 sigma='+str(args.sigma)) if args.demo else args.file}，仅估算容量，不预测 GPU 时间")
    print(f"请求 {len(rows)}，输出 {sum(o for _,o,_ in rows):,}，块大小 {b}，每轮位置上限 {args.budget}")
    print(f"可用块数  pure={pure:,}  dual={dual:,}，两组使用相同的请求顺序和长度")
    known = [(p, o, last) for p, o, last in rows if last is not None]
    if known:
        denom = sum(p + o - 1 for p, o, _ in known)
        large = sum(p + last - 1 for p, _, last in known if last)
        print(f"已知路由的 {len(known)} 条请求，无复用且无抢占时 8B 覆盖 {large:,}/{denom:,} = {large/denom:.2%}")
    print("chunk 只检查当轮新增块，full+N 在新入场及恢复时为每条请求额外留 N 个位置，向上取整到块。")
    print("events 抢占次数，unique 被抢请求数，worst 单请求最多次数。")
    print(f"quick 为上次被抢后新生成不足 {b} 个 token 就再次被抢的次数，lost 丢弃位置数，peak 峰值块数。")
    print(f"{'mode':<16}{'cap':>5}{'events':>9}{'unique':>9}{'worst':>8}{'quick':>8}{'lost':>13}{'peak':>10}{'steps':>10}")
    def run(name, cap, blocks, guard=None):
        d = replay(rows, cap, blocks, b, args.budget, guard)
        print(f"{name:<16}{cap:>5}" + "".join(f"{d[k]:>{w},}" for k, w in
              zip(("events", "unique", "worst", "quick", "lost", "peak", "steps"), (9, 9, 8, 8, 13, 10, 10))), flush=True)
        return d
    run("pure/chunk", caps[0], pure)
    first = None
    for cap in caps:
        d = run("dual/chunk", cap, dual)
        if cap == caps[0]:
            first = d["first"]
    for g in guards:
        run(f"dual/full+{g}", caps[0], dual, g)
    if first:
        t, active, used, delta = first
        print(f"dual/chunk 在 cap={caps[0]} 时首次抢占发生于第 {t} 轮，在场 {active}，已用 {used} 块，还需 {delta} 块。")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(f"无法回放，{exc}")
