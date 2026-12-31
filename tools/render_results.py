"""Render a public Markdown snapshot from engine/full_report.py, using only stdlib."""
import argparse
from datetime import datetime
import json
from pathlib import Path


CORE = ("warm", "euc_time", "euc_graph", "hyp_time", "hyp_graph")
EXTRA = ("hyp_drop", "hyp_filter")
SUBSETS = ("all", "initially_unsolved")
CONTRASTS = (
    ("双曲模型（图标签 − 时间标签）", "hyp_graph_minus_hyp_time"),
    ("欧氏模型（图标签 − 时间标签）", "euc_graph_minus_euc_time"),
    ("图标签下双曲 − 欧氏", "hyp_graph_minus_euc_graph"),
    ("时间标签下双曲 − 欧氏", "hyp_time_minus_euc_time"),
    ("曲率与标签的交互效应", "graph_interaction"),
)


def job(task, arm, seed):
    return f"{task}_w{seed}" if arm == "warm" else f"{task}{seed}_{arm}"


def rejection(reason):
    # Raw validation errors can contain private paths. Publish only categories.
    for token, category in (("checkpoint", "检查点"), ("SHA-256", "文件摘要"),
                            ("seed", "种子"), ("window", "评估窗口"), ("manifest", "窗口清单"),
                            ("protocol", "评估协议"), ("summary", "汇总一致性"),
                            ("DONE", "训练完成标记"), ("arm", "模型类型")):
        if token in reason:
            return category + "校验失败"
    return "结果校验失败"


def score(task, data, arm, seed):
    name = job(task, arm, seed)
    status = data["status"].get(name, {})
    state = status.get("state")
    if name in data["errors"] or state == "invalid":
        return "已排除"
    if state != "verified":
        return {"trained": "待评估", "evaluating": "评估中"}.get(state, "未完成")
    row = data["per_seed"][str(seed)]
    scores = []
    for subset in SUBSETS:
        n = row[subset]["n"]
        scores.append(f"{row[subset]['arms'][arm]['wins']}/{n}" if n else "无样本")
    return " · ".join(scores)


def random_score(data):
    control = data["models"].get("random")
    if control is None:
        return "未通过校验" if any(k.endswith("_audit") for k in data["errors"]) else "未完成"
    scores = []
    for subset in SUBSETS:
        row = control[subset]
        n = row["n"]
        # With at most 50 windows, four decimal places uniquely recover wins.
        scores.append(f"{round(row['mean_sr_pct'] * n / 100)}/{n}" if n else "无样本")
    return " · ".join(scores)


def effect(row):
    if not row["n"]:
        return "无样本"
    if row["gain_pp"] is None:
        return "未完成"
    ci = row["ci95_pp"]
    interval = f"［{ci[0] or 0:.2f}, {ci[1] or 0:.2f}］" if ci else "（区间不可估）"
    value = row["gain_pp"]
    return (f"{value:+.2f}" if value else "0.00") + " " + interval


def averages(tasks):
    """Keep partial runs out of the cross-task summary."""
    if not all(tasks[t]["core_complete"] for t in ("cube", "scene")):
        return []
    lines = ["## 三个训练种子的平均成功率", "",
             "单位为 %。± 后为训练种子间的样本标准差。每个种子重复使用相同窗口。"
             "下方的配对差区间则反映对源轨迹重新抽样的波动。", "",
             "| 模型 | Cube-S 全部 | Cube-S 初始未达标 | Scene 全部 | Scene 初始未达标 |",
             "|---|---:|---:|---:|---:|"]
    for arm in CORE:
        cells = []
        for task in ("cube", "scene"):
            model = tasks[task]["models"][arm]
            for name in SUBSETS:
                row = model[name]
                if not row["n"]:
                    cells.append("无样本")
                else:
                    value = f"{row['mean_sr_pct']:.2f}"
                    if row["sd_pp"] is not None:
                        value += f" ± {row['sd_pp']:.2f}"
                    cells.append(value)
        lines.append(f"| `{arm}` | " + " | ".join(cells) + " |")
    return lines + [""]


def section(task, data, seeds):
    names = {job(task, a, s): f"{a}（{s}）" for a in CORE + EXTRA for s in seeds}
    names[task+"_audit"] = "随机动作与回放对照"
    progress = "主实验种子齐全" if data["core_complete"] else "主实验尚未完成"
    random = random_score(data)
    if "random" in data["models"]:
        random = "成功局数为 " + random
    lines = ["## Cube-S" if task == "cube" else "## Scene", "",
             f"已验证 **{data['verified']}/{len(CORE)*len(seeds)+len(EXTRA)}** 个模型，{progress}。"
             f"随机策略（`random`）**{random}**。", ""]
    if data["errors"]:
        rejected = "，".join(f"{names.get(name, '其他记录')} {rejection(err)}"
                             for name, err in data["errors"].items())
        lines += [f"> **已排除 {len(data['errors'])} 条记录**。{rejected}。", ""]

    lines += ["| 模型 / 训练种子 | " + " | ".join(map(str, seeds)) + " |",
              "|---|" + "---:|" * len(seeds)]
    for arm in CORE + EXTRA:
        cells = [score(task, data, arm, s) if arm in CORE or s == seeds[0] else "未安排"
                 for s in seeds]
        lines.append(f"| `{arm}` | " + " | ".join(cells) + " |")

    lines += ["", "| 配对差（百分点） | 共同训练种子 | 全部［95% CI］ | 初始未达标［95% CI］ |",
              "|---|---|---:|---:|"]
    for label, key in CONTRASTS:
        row = data["pairwise"].get(key)
        if not row or not row["seeds"]:
            lines.append(f"| {label} | 无共同结果 | 未完成 | 未完成 |")
            continue
        shared = "、".join(map(str, row["seeds"]))
        if not row["complete"]:
            shared += f"（{len(row['seeds'])}/{len(seeds)}）"
        lines.append(f"| {label} | {shared} | {effect(row['all'])} | {effect(row['initially_unsolved'])} |")
    return lines + [""]


def render(report):
    tasks, seeds = report["tasks"], report["training_seeds"]
    timestamp = datetime.fromisoformat(report["time"].replace("Z", "+00:00")).isoformat(sep=" ")
    total = len(tasks) * (len(CORE)*len(seeds) + len(EXTRA))
    verified = sum(d["verified"] for d in tasks.values())
    core = sum(len(d["models"].get(a, {}).get("seeds", [])) for d in tasks.values() for a in CORE)
    planned = len(tasks) * len(CORE) * len(seeds)
    integrity = "已核对检查点 SHA-256" if report["verify_checkpoints"] else "未复核检查点 SHA-256"
    lines = [
        "# Hyper-JEPA 开发集结果", "",
        f"报告生成时间为 {timestamp}。已验证 **{verified}/{total}** 个模型，"
        f"其中主实验 **{core}/{planned}**，消融实验 **{verified-core}/{total-planned}**。{integrity}。", "",
        "> 本页只展示 OGBench 开发集表现。不能据此宣称达到 SOTA。", "",
        "每格依次列出 **全部窗口 · 初始未达标窗口** 的成功局数/总局数。每个任务共 50 个窗口，"
        "各训练种子共用同一批窗口和一份随机动作对照。"
        f"`hyp_drop` 和 `hyp_filter` 只安排种子 {seeds[0]}。", "",
    ]
    lines += averages(tasks)
    for task in ("cube", "scene"):
        lines += section(task, tasks[task], seeds)
    lines += [
        "## 如何解读", "",
        "- `euc` 和 `hyp` 分别代表欧氏与双曲几何，`time` 和 `graph` 分别代表时间与图标签。",
        "- `warm` 用终点 L2 距离规划，其余模型用轨迹代价。与 `warm` 的差值包含规划代价改变的影响。",
        "- 配对差按表中顺序相减。交互效应等于双曲模型的图标签增益减去欧氏模型的图标签增益。",
        f"- 每个窗口先对共同训练种子的差值取平均，再按源轨迹整簇重采样 {report['bootstrap']['reps']:,} 次。"
        "95% 置信区间以已训练模型和规划种子为条件，不涵盖重新训练带来的波动。",
    ]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("results/full_dev/full_report.json"))
    p.add_argument("--out", type=Path, default=Path("docs/RESULTS.md"))
    args = p.parse_args()
    text = render(json.loads(args.input.read_text(encoding="utf8")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
