"""Render paired D05/D06 development results using only the standard library."""
import argparse
import json
import math
from pathlib import Path

TASKS = {"cube": ("Cube-S", 32), "scene": ("Scene", 43)}
ARMS = ("euc_time", "euc_graph", "hyp_time", "hyp_graph")
SEEDS = (42, 1337, 3407)
MODES = {"D05": ("fast", "short", "frequent"), "D06": ("smooth",)}


def require(ok):
    if not ok:
        raise ValueError("结果未通过完整性检查")


def number(value):
    require(type(value) in (int, float) and math.isfinite(value))
    return value


def rows_for(phase, data):
    # Only render labels from constants and checked numeric fields. Never print
    # arbitrary job names, error messages, input paths or summary metadata.
    require(data["invalid"] == [] and isinstance(data["missing"], list))
    requested = data["training_seeds"]
    require(requested and len(set(requested)) == len(requested))
    require(all(type(s) is int and s in SEEDS for s in requested))
    require(set(data["tasks"]) == set(TASKS))
    found = []
    count = 0
    for task in TASKS:
        variants = data["tasks"][task]
        require(variants and set(variants) <= set(MODES[phase]))
        for mode in MODES[phase]:
            if mode not in variants:
                continue
            table = variants[mode]
            require(table and set(table) <= set(ARMS))
            for arm in ARMS:
                if arm not in table:
                    continue
                group = table[arm]
                if mode in ("short", "frequent") and arm != "hyp_graph":
                    require(group == {"state": "not_scheduled"})
                    continue
                require(group["invalid"] == [])
                seeds, missing = group["seeds"], group["missing"]
                require(sorted(seeds + missing) == sorted(requested))
                require(set(group["per_seed"]) == set(map(str, seeds)))
                state = "missing" if not seeds else "partial" if missing else "complete"
                require(group["state"] == state)
                count += len(seeds)
                found.append((task, mode, arm, group))
    require(count == data["verified"] and len(found)*len(requested) == data["planned"]
            and count + len(data["missing"]) == data["planned"])
    return found


def tally(row, n):
    require(row["n_pairs"] == n)
    wins = [row[side]["wins"] for side in ("reference", "candidate")]
    require(all(type(w) is int and 0 <= w <= n for w in wins))
    require(wins[1] - wins[0] == row["candidate_only"] - row["reference_only"])
    return wins


def cells(task, group, subset):
    if not group["seeds"]:
        return ["缺失", "—", "—", "—"]
    windows = 50 if subset == "all" else TASKS[task][1]
    n = windows * len(group["seeds"])
    row = group[subset]
    require(row["n_windows"] == windows)
    before, after = tally(row, n)
    gain = number(row["gain_pp"])
    require(abs(gain - 100*(after-before)/n) < 0.0001)
    lo, hi = map(number, row["ci95_pp"])
    require(-100 <= lo <= hi <= 100)
    cost = [number(row[side]["mean_candidate_block_predictions"])
            for side in ("reference", "candidate")]
    require(min(cost) > 0)
    net, totals = [], [0, 0]
    for seed in SEEDS:
        if seed not in group["seeds"]:
            net.append("缺" if seed in group["missing"] else "—")
            continue
        x, y = tally(group["per_seed"][str(seed)][subset], windows)
        totals[0] += x
        totals[1] += y
        net.append(f"{y-x:+d}" if y != x else "0")
    require(totals == [before, after])
    return [f"{before}/{n} → {after}/{n}",
            f"{gain:+.2f} ［{lo or 0:.2f}, {hi or 0:.2f}］",
            f"{cost[1]/cost[0]:.2f}×", " / ".join(net)]


def render(d05, d06=None):
    lines = ["# Hyper-JEPA 规划器配对实验", "",
             "各方案与 [D01](RESULTS.md) 的同一模型对比，使用相同检查点、开发窗口与规划种子。", ""]
    groups = []
    for phase, data in (("D05", d05), ("D06", d06)):
        if phase == "D06" and data is None:
            lines.append("- D06 尚无汇总。")
            continue
        groups.extend(rows_for(phase, data))
        boot = data["bootstrap"]
        require(boot["unit"] == "source_episode" and type(boot["reps"]) is int and boot["reps"] > 0)
        require(type(data["verify_checkpoints"]) is bool)
        check = "已复核权重文件 SHA-256" if data["verify_checkpoints"] else "仅比对记录中的权重 SHA-256"
        state = f"缺 {len(data['missing'])} 项" if data["missing"] else "本次汇总齐全"
        lines.append(f"- **{phase}** 通过 {int(data['verified'])}/{int(data['planned'])} 项，{state}。"
                     f"{check}，按源轨迹重采样 {boot['reps']:,} 次。")
    lines += ["",
              "D01 预测并执行 5 块，每次搜索 10 轮。D05 每次只执行 1 块。"
              "`fast` 预测 5 块、搜索 2 轮，`short` 预测 1 块、搜索 10 轮，"
              "`frequent` 预测 5 块、搜索 10 轮。后两项只安排了 `hyp_graph`。"
              "D06 的 `smooth` 保持 D01 预算，只把采样噪声改为相邻动作相关的 AR(1)，ρ = 0.8。", "",
              "净胜局按训练种子 42 / 1337 / 3407 排列。缺表示未完成，— 表示未纳入本次汇总。"
              "每行只统计已配对的种子。差值按新方案减 D01 计算，单位为百分点。"
              "开销比为每局实际平均候选预测块数之比，包含提前成功的影响。"]
    for subset, title in (("all", "全部窗口"), ("initially_unsolved", "初始未达标窗口")):
        den = "各 50 个" if subset == "all" else "分别有 32、43 个"
        lines += ["", f"## {title}", "", f"每个训练种子的 Cube-S 与 Scene {den}窗口。", "",
                  "| 任务 | 方案 | 模型 | D01 → 新方案（成功局 / 配对局） | 差值［95% CI］ | 开销比 | 逐种子净胜局 |",
                  "|---|---|---|---:|---:|---:|---:|"]
        for task, mode, arm, group in groups:
            row = [TASKS[task][0], f"`{mode}`", f"`{arm}`", *cells(task, group, subset)]
            lines.append("| " + " | ".join(row) + " |")
    lines += ["", "同一源轨迹中的所有窗口和训练种子共同重采样。区间以已训练模型和固定规划种子为条件，"
              "不涵盖重新训练的波动。上述结果仅用于开发集诊断。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("results/planning"))
    parser.add_argument("--out", type=Path, default=Path("docs/PLANNER_RESULTS.md"))
    args = parser.parse_args()
    try:
        d05 = json.loads((args.input_dir/"d05_summary.json").read_text(encoding="utf8"))
        second = args.input_dir/"d06_summary.json"
        d06 = json.loads(second.read_text(encoding="utf8")) if second.exists() else None
        require(not second.exists() or isinstance(d06, dict))
        output = render(d05, d06)
    except (KeyError, TypeError, OSError, ValueError, ArithmeticError):
        parser.error("缺少 D05 汇总或存在无效记录。请先核对数据，结果页未更新。")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(output, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
