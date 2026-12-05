"""Summarize a completed whole-encoder or end-to-end experiment against its paired control."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from report_g53_encoder_pair import CASES, FLUCT, KINETIC, LEADS, PRESSURE, PROJECT, SHELL, VEL, WALL, read


MODELS = Path("/root/autodl-tmp/model")
G53 = MODELS / "g53_encoder_pair"
G54 = MODELS / "g54_full_encoder"
G55 = MODELS / "g55_end_to_end"
PHASES = {
    "g54": ("第一项：全编码器解冻", [(G53, "parent", "续训前"), (G53, "frozen", "冻结对照"),
                                     (G53, "joint", "仅解冻末层"), (G54, "full", "全编码器解冻")]),
    "g55": ("第二项：端到端联合训练", [(G53, "parent", "续训前"), (G55, "frozen", "配对冻结组"),
                                      (G55, "joint", "端到端联合组")]),
}
PALETTE = ["#778692", "#1a659e", "#b077a4", "#bf542e"]


def spatial_for(root, arm, case):
    if root == G53:
        row = read(root / "spatial/summary.json")["cases"][case]
        return row["frozen" if arm == "parent" else arm]
    return read(root / "spatial" / arm / "summary.json")["cases"][case]["metrics"]


def energy_ratios(cell):
    e = cell["energy"]
    truth, mean, members = (e[k] for k in ("truth", "mean_field", "mean_members"))
    return (mean[KINETIC] / truth[KINETIC], members[KINETIC] / truth[KINETIC],
            mean[FLUCT] / truth[FLUCT], members[FLUCT] / truth[FLUCT],
            mean["band_energy_m2_s2"][-1] / truth["band_energy_m2_s2"][-1])


def draw(title, results, filename):
    plt.rcParams.update({"font.family": ["WenQuanYi Zen Hei", "DejaVu Sans"], "axes.unicode_minus": False})
    fig, grid = plt.subplots(2, 3, figsize=(14.6, 7.8))
    fig.subplots_adjust(left=.08, right=.975, top=.80, bottom=.15, hspace=.49, wspace=.31)
    fig.text(.065, .931, title.replace("：", "   "), fontsize=22, color="#1c3443")
    fig.text(.065, .878, "四帧历史自由滚动，每工况三个开发起点；16 个成员逐一解码为物理场。", fontsize=12, color="#4a626f")
    for i, (case, label) in enumerate(CASES.items()):
        for j, metric in enumerate(["压力 RMSE（Pa）", "平均场波动动能 / CFD", "百步三维速度谱"]):
            ax = grid[i, j]
            for m, (name, result) in enumerate(results.items()):
                rows = result["cases"][case]
                pooled = rows["pooled"]
                if j < 2:
                    y = [pooled[str(h)]["scores"][PRESSURE] if j == 0 else energy_ratios(pooled[str(h)])[2] for h in LEADS]
                    ax.plot(LEADS, y, marker=["x", "o", "s", "^"][m], color=PALETTE[m], lw=1.7, ms=4.6, label=name)
                else:
                    edges = np.array(rows["k_edges_rad_m"])
                    k = (edges[1:] + edges[:-1]) / 2
                    spectra = pooled["100"]["energy"]
                    if m == 0:
                        ax.semilogy(k, spectra["truth"]["shell_energy_m2_s2"], color="#162d32", lw=2, label="CFD")
                    ax.semilogy(k, spectra["mean_field"]["shell_energy_m2_s2"], color=PALETTE[m], lw=1.6)
            if j < 2:
                ax.set_xscale("log")
                ax.set_xticks(LEADS, labels=[str(h) for h in LEADS])
                ax.minorticks_off()
                if j == 1:
                    ax.axhline(1, color="#687c7d", linestyle=":", lw=1)
                if i == 1:
                    ax.set_xlabel("预测时距（原生步）")
            else:
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"1e{int(round(np.log10(v)))}"))
                if i == 1:
                    ax.set_xlabel("径向波数（rad/m）")
            ax.set_title(label + "   ·   " + metric, fontsize=11.5, loc="left")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e1e8ea")
    labels = grid[0, 0].get_legend_handles_labels()
    fig.legend(*labels, ncol=len(results), frameon=False, loc="center right", bbox_to_anchor=(.975, .883), fontsize=10.4)
    fig.text(.065, .054, "波动动能逐场扣除流体区空间均值。能谱为速度场的 48 个径向波数壳所含比动能（m²/s²）；黑线是相同百步目标的 CFD。", fontsize=10.7)
    fig.savefig(filename, dpi=165)
    plt.close(fig)


def produce(phase, out):
    title, runs = PHASES[phase]
    results = {label: read(root / "eval" / arm / "summary.json") for root, arm, label in runs}
    assert all(r["completed"] and not r["identity"]["blind_used"] for r in results.values())
    sources = read(G53 / "source/report.json")
    assert all(r["identity"]["seeds"] == sources["member_seeds"] for r in results.values())
    first = phase == "g54"
    description = ("本项沿用 G53 的 4 步训练目标，固定解码器和 G51 未来潜场标签。比较完整编码路径与末层投影、冻结编码器。"
                   if first else "两组共用四步预测与真实 CFD 同帧重构目标。冻结组更新时序模型，联合组同时更新编码器、时序模型、解码器与物理输出头。")
    out.mkdir(parents=True, exist_ok=True)
    image = out / (phase + "_开发集.png")
    draw(title, results, image)
    lines = ["# " + title, "", description, "", f"![配对开发评估]({image.name})", "",
             "## 百步预测", "",
             "| 工况 | 训练方案 | 速度向量（m/s） | 压力（Pa） | 首层速度（m/s） | 侧壁法向（m/s） |",
             "|---|---|---:|---:|---:|---:|"]
    for case, case_name in CASES.items():
        rows = [(name, sources["evaluation"][key]["cases"][case]["100"])
                for key, name in (("hold", "末帧保持"), ("damped", "衰减外推"))]
        rows += [(name, result["cases"][case]["pooled"]["100"]["scores"]) for name, result in results.items()]
        for name, s in rows:
            lines.append(f"| {case_name} | {name} | {s[VEL]:.5f} | {s[PRESSURE]:.4f} | {s[SHELL]:.5f} | {s[WALL]:.5f} |")
    lines.extend(["", "各列为三维流体域或指定近壁区域的 RMSE。每工况同一条轨迹的三个重叠起点均纳入汇总。"
                  "预测中只提供起报帧及前三帧。逐成员解码，按同一规则校正起报帧重构残差，再对 16 成员取平均。", "",
                  "### 各起点相对本项冻结对照的百步变化", "",
                  "下表用候选模型的 RMSE 减去相同起点冻结组的 RMSE。负值表示误差下降。", "",
                  "| 工况 | 起报索引 | 速度差（m/s） | 压力差（Pa） | 侧壁法向差（m/s） |",
                  "|---|---:|---:|---:|---:|"])
    for case, label in CASES.items():
        for origin in results[runs[-1][2]]["cases"][case]["origins"]:
            row_path = Path(case) / f"issue{origin}.json"
            rows = [read(root / "eval" / arm / row_path) for root, arm, _ in (runs[1], runs[-1])]
            reference, candidate = rows
            assert reference["history_sha256"] == candidate["history_sha256"]
            assert reference["target_sha256"] == candidate["target_sha256"]
            ref, pred = (row["leads"]["100"]["scores"] for row in rows)
            lines.append(f"| {label} | {origin} | {pred[VEL]-ref[VEL]:+.5f} | "
                         f"{pred[PRESSURE]-ref[PRESSURE]:+.4f} | {pred[WALL]-ref[WALL]:+.5f} |")
    lines.extend(["", "## 百步能量", "",
                  "| 工况 | 训练方案 | 平均场总比动能 / CFD | 成员平均总比动能 / CFD | 平均场波动比动能 / CFD | 成员平均波动比动能 / CFD | 平均场 ≤4 格波段 / CFD |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for case, label in CASES.items():
        hold = next(iter(results.values()))["cases"][case]["pooled"]["100"]["energy_ratios_to_cfd"]["hold"]
        lines.append(f"| {label} | 末帧保持 | {hold['kinetic']:.4f} | — | {hold['fluctuation']:.4f} | — | {hold['short_band']:.4f} |")
        for name, result in results.items():
            values = energy_ratios(result["cases"][case]["pooled"]["100"])
            lines.append("| " + label + " | " + name + " | " + " | ".join(f"{x:.4f}" for x in values) + " |")
    lines.extend(["", "## 百步能谱与集合概率评分", "",
                  "波段列给出平均场的波段能量与同一 CFD 目标之比，1 表示一致。全谱相对误差为 48 个壳的能量绝对差之和除以 CFD 谱能量之和，越低越好。"
                  "这两个量分别反映分尺度偏差和整个能谱的偏差。", "",
                  "| 工况 | 方案 | >8 格能量 / CFD | 4–8 格能量 / CFD | 平均场全谱相对误差 | 成员平均谱相对误差 | 公平压力 CRPS（Pa） | 公平速度 Energy Score（m/s） |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for case, label in CASES.items():
        for i, (name, result) in enumerate(results.items()):
            cell = result["cases"][case]["pooled"]["100"]
            energy, ratios = cell["energy"], cell["energy_ratios_to_cfd"]
            truth = np.asarray(energy["truth"]["band_energy_m2_s2"])
            if i == 0:
                bands = np.asarray(energy["hold"]["band_energy_m2_s2"]) / truth
                lines.append(f"| {label} | 末帧保持 | {bands[0]:.4f} | {bands[1]:.4f} | "
                             f"{ratios['hold']['relative_spectral_l1']:.4f} | — | — | — |")
            bands = np.asarray(energy["mean_field"]["band_energy_m2_s2"]) / truth
            prob = cell["probability"]
            lines.append(f"| {label} | {name} | {bands[0]:.4f} | {bands[1]:.4f} | "
                         f"{ratios['mean_field']['relative_spectral_l1']:.4f} | {ratios['mean_members']['relative_spectral_l1']:.4f} | "
                         f"{prob['fair_pressure_crps_pa']:.4f} | {prob['fair_velocity_energy_m_s']:.5f} |")
    lines.extend(["", "成员平均谱先对每个成员计算能谱，再平均并与 CFD 谱比较。公平概率评分逐流体体素比较 16 个成员与 CFD，使用不同成员对作有限集合校正，两项均越低越好。"
                  "速度 Energy Score 的单位是 m/s，物理比动能的单位是 m²/s²。末帧保持为单一确定场，表中仅报告其物理量。"])
    lines.extend(["", "## 同帧重构", "",
                  "| 工况 | 训练方案 | 速度（m/s） | 压力（Pa） | 首层速度（m/s） | 侧壁法向（m/s） | 总比动能 / CFD | 波动比动能 / CFD | ≤4 格波段 / CFD |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for case, label in CASES.items():
        for root, arm, name in runs:
            row = spatial_for(root, arm, case)
            s, e = row["rmse_si"], row["energy_ratios_to_cfd"]
            vals = [s[VEL], s[PRESSURE], s[SHELL], s[WALL], e[KINETIC], e[FLUCT], e["lambda_le_4_cells"]]
            lines.append("| " + label + " | " + name + " | " + " | ".join(f"{x:.5f}" for x in vals) + " |")
    lines.extend(["", "同帧评估用目标帧自己的背景统计量。Re = 4 万和 50 万分别覆盖原生帧 753–901 和 1053–1201，"
                  "各 149 帧。波动能量在每帧上逐分量减去流体区空间均值。三维谱固定固体掩码、Hann 窗、窗功率校正及 48 波数壳。"
                  "百步预测在两个工况分别对应 5.0 秒和 1.5 秒。各开发工况仅一条独立轨迹，Re = 10 万留待盲测。",
                  "", "## 训练条件", "",
                  "所有续训组从同一 G51 空间模型和同一 Stage 2 检查点独立开始。训练使用 Re = 30 万和 300 万的完整时序，"
                  "分别有 1,244 和 1,994 个四帧输入、四帧目标的窗口。每组按相同的次序遍历一次，批量 24，末批 22，"
                  "共更新 135 次，训练种子 8407。采用整轮末次权重。百步自由预测逐步回填模型输出。", ""])
    if first:
        lines.append("完整编码路径有 5,711,416 个可训练参数，覆盖卷积和空间 Transformer。编码器和时序模型学习率均为 2×10⁻⁵。"
                     "未来潜场标签来自原 G51 编码器，第 4 步解码监督使用 CFD 速度、压力，并提高近壁权重。"
                     "本组的整轮平均训练损失未落盘，末批损失、135 次更新记录及终态权重已独立核验。")
    else:
        lines.append("时序模型学习率为 2×10⁻⁵，联合组的编解码器学习率为 2×10⁻⁶。每批用当时的编码器生成未来潜场标签并截断标签梯度。"
                     "第 4 步的真实 CFD 速度和压力监督通过预测回传。对最后一帧观测另加归一化速度、压力重构，各权重 1。"
                     "潜场 probe 的拟涡能和 16 箱对数能谱两组损失各权重 0.01。上图的 48 壳能谱直接从物理速度场计算，作为独立验收指标。"
                     "两组分别使用各自的终态时序权重和配套编解码器。")
    lines.extend(["", "## 逐起点开发评分", ""])
    for root, arm, label in runs:
        lines.append(f"- [{label}]({root}/eval/{arm}/summary.json)")
    file = out / (phase + "_实验结果.md")
    file.write_text("\n".join(lines) + "\n")
    return file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("--out", type=Path, default=PROJECT / "artifacts/full_encoder_joint")
    args = parser.parse_args()
    print(produce(args.phase, args.out))
