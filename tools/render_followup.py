"""Render only validated, aggregate D07 and D08 paired results."""
import argparse
import json
from pathlib import Path

from render_planners import require, number, tally

TASKS = {"cube": "Cube-S", "scene": "Scene"}
REFS = {"smooth_minus_base": "原采样双曲图", "hyp_graph_minus_hyp_time": "平滑双曲时间",
        "hyp_graph_minus_euc_graph": "平滑欧氏图", "hyp_graph_minus_euc_time": "平滑欧氏时间"}
SUBSETS = ("all", "initially_unsolved")


def measurement(row):
    n = row["n_pairs"]
    require(type(n) is int and 0 < n <= 150)
    a, b = tally(row, n)
    gain = number(row["gain_pp"])
    lo, hi = map(number, row["ci95_pp"])
    require(abs(gain - 100*(b-a)/n) < 0.0001 and -100 <= lo <= hi <= 100)
    return f"{a}/{n} → {b}/{n}", f"{gain:+.2f} [{lo or 0:.2f}, {hi or 0:.2f}]"


def render(first, second):
    for report, count, seeds in ((first, 4, [42]), (second, 30, [42, 1337, 3407])):
        require(report["split"] == "dev" and report["verified"] == count)
        require(report["training_seeds"] == seeds and report["verify_checkpoints"] is True)
        require(report["bootstrap"]["reps"] == 10000 and report["bootstrap"]["unit"] == "source_episode")
        require(set(report["tasks"]) == set(TASKS))
    require(second["window_seed"] == 20261231)
    lines = ["# 动作排序和新轨迹复核", "",
             "[实验台账](EXPERIMENTS.md) · [原始结果](RESULTS.md) · [原窗口的规划改进](PLANNER_RESULTS.md)", "",
             "所有表格均为仿真开发集。箭头表示参考组到候选组，差值单位为百分点，方括号为配对 95% 区间。"
             "按源轨迹整簇重采样 10,000 次。区间以当前权重和规划种子为条件，未做多重比较校正。", "",
             "## D07 只改训练", "",
             "对比 D01 与增加动作排序损失的模型。双方使用原 CEM、种子 42 和原窗口。只有一个训练种子。", "",
             "| 任务 | 读出 | 全部 | 差值 | 初始未达标 | 差值 |", "|---|---|---:|---:|---:|---:|"]
    for task, title in TASKS.items():
        for arm, label in (("hyp_graph","双曲图"), ("euc_graph","欧氏图")):
            group = first["tasks"][task][arm]
            cells = [title, label]
            for subset, n in zip(SUBSETS, (50, 32 if task == "cube" else 43)):
                row = group[subset]
                require(row["n_pairs"] == n)
                cells.extend(measurement(row))
            lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## D08 固定 D01 模型，换一批开发轨迹", "",
              "每项任务取其余 50 条开发源轨迹，每条一个新窗口。所有模型均在这些新窗口上重新评估。"
              "未使用 D07 的模型。各任务与 D01 闭环评估的源轨迹重叠数均为 0。"
              "训练期间的其他开发诊断可能接触过这些轨迹。", "",
              "所有行的候选组都是平滑采样下的双曲图。第一行参考组只换采样方式，后三行只换模型。"
              "逐种子净胜按 42、1337、3407 的顺序列出。三个种子复用同一批窗口。"]
    for task, title in TASKS.items():
        block = second["tasks"][task]
        require(block["n_windows"] == block["source_episodes"] == 50 and block["d01_overlap"] == 0)
        require(block["regenerated_panel"] is True)
        hard = block["initially_unsolved"]
        require(type(hard) is int and 0 < hard <= 50)
        lines += ["", f"### {title}", "", f"共 50 个窗口，其中 {hard} 个初始未达标。", "",
                  "| 参考组 | 全部 | 差值 | 初始未达标 | 差值 | 未达标逐种子净胜 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for key, label in REFS.items():
            group = block["contrasts"][key]
            require(group["candidate"] == "smooth_hyp_graph")
            cells = [label]
            for subset, n in zip(SUBSETS, (50, hard)):
                row = group[subset]
                require(row["n_pairs"] == 3*n and row["n_windows"] == n)
                cells.extend(measurement(row))
                parts = [tally(group["per_seed"][str(s)][subset], n) for s in (42,1337,3407)]
                require([sum(t) for t in zip(*parts)] == tally(row, 3*n))
            cells.append(" / ".join(f"{b-a:+d}" if b != a else "0" for a,b in parts))
            lines.append("| " + " | ".join(cells) + " |")
        audit = block["audit"]
        replay, random = audit["replay"], audit["random"]
        require(replay["hard_n"] == random["hard_n"] == hard)
        require(all(type(m["hard_wins"]) is int and 0 <= m["hard_wins"] <= hard
                    for m in (replay, random)))
        lines += ["", f"初始未达标窗口中，随机动作成功 {random['hard_wins']}/{hard}，"
                  f"原轨迹回放成功 {replay['hard_wins']}/{hard}。"]
        if replay["hard_wins"] < hard:
            check = audit["replay_success_only"]["initially_unsolved"]
            require(check["n_windows"] == replay["hard_wins"])
            count, gain = measurement(check)
            lines.append(f"敏感性分析只保留回放成功的初始未达标窗口，双曲图由原采样改为平滑采样后为 {count}，"
                         f"差值为 {gain} 个百分点。上表仍保留回放失败的窗口。")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("results/planning"))
    parser.add_argument("--out", type=Path, default=Path("docs/FOLLOWUP.md"))
    cfg = parser.parse_args()
    reports = [json.loads((cfg.input_dir/(name+"_summary.json")).read_text(encoding="utf8"))
               for name in ("d07", "d08")]
    output = render(*reports)
    cfg.out.parent.mkdir(parents=True, exist_ok=True)
    cfg.out.write_text(output, encoding="utf8", newline="\n")
