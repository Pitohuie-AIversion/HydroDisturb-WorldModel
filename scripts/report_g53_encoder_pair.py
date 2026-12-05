"""Summarize the paired encoder fine-tuning experiment on the registered development trajectories."""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


PROJECT = Path(__file__).resolve().parents[1]
CASES = {"re40k": "Re = 4 万", "re500k": "Re = 50 万"}
METHODS = {"parent": "续训前", "frozen": "冻结对照", "joint": "解冻投影"}
COLORS = {"parent": "#808c99", "frozen": "#2771a5", "joint": "#bc581c"}
LEADS = (1, 2, 10, 45, 100)
VEL = "velocity_vector_rmse_m_s"
PRESSURE = "pressure_rmse_pa"
SHELL = "first_shell_velocity_vector_rmse_m_s"
WALL = "wall_normal_velocity_rmse_m_s"
FLUCT = "fluctuation_m2_s2"
KINETIC = "kinetic_m2_s2"


def read(path):
    return json.loads(path.read_bytes())


def ratio(row, field, energy_type):
    return row["energy"][field][energy_type] / row["energy"]["truth"][energy_type]


def plot(arms, out):
    plt.rcParams.update({"font.family": ["WenQuanYi Zen Hei", "DejaVu Sans"], "axes.unicode_minus": False})
    fig, axs = plt.subplots(2, 3, figsize=(14.1, 7.9))
    fig.subplots_adjust(left=.080, right=.975, top=.797, bottom=.154, wspace=.38, hspace=.52)
    fig.text(.065, .932, "更新编码器末层后，百步预测改变了多少？", size=23, color="#193547")
    fig.text(.066, .885, "相同权重起步  ·  相同训练窗口与随机种子  ·  每个起点输入四帧 CFD", size=13, color="#4a626f")
    for r, (case, re_label) in enumerate(CASES.items()):
        for col, label in enumerate(["压力 RMSE（Pa）", "圆柱侧壁法向速度 RMSE（m/s）", "平均场空间波动动能 / CFD"]):
            ax = axs[r, col]
            for arm, name in METHODS.items():
                points = [arms[arm]["cases"][case]["pooled"][str(h)] for h in LEADS]
                y = [p["scores"][PRESSURE if col == 0 else WALL] if col < 2 else ratio(p, "mean_field", FLUCT) for p in points]
                ax.plot(LEADS, y, color=COLORS[arm], marker={"parent": "x", "frozen": "o", "joint": "^"}[arm],
                        linewidth=1.8, markersize=5, label=name, linestyle="--" if arm == "parent" else "-")
            if col == 2:
                ax.axhline(1, linestyle=":", color="#74817d", linewidth=1.2)
            ax.set_xscale("log")
            ax.set_xticks(LEADS, labels=[str(h) for h in LEADS])
            ax.minorticks_off()
            if r == 1:
                ax.set_xlabel("自由滚动步数")
            ax.set_title(re_label + "   ·   " + label, fontsize=11.8, loc="left")
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#a6b6bd")
            ax.grid(axis="y", color="#dce5e7")
            ax.tick_params(length=3, colors="#39505e")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="center right", bbox_to_anchor=(.97, .89),
               ncol=3, frameon=False, fontsize=11)
    fig.text(.066, .066, "每个工况为一条开发轨迹、三个起点。逐成员解码 16 个物理场，再取集合平均。波动项扣除各速度分量的流体域空间均值。", size=11, color="#4a626f")
    fig.text(.066, .029, "横轴按对数显示。100 个原生时间步在 Re = 4 万、50 万分别对应 5.0 秒、1.5 秒。", size=11, color="#4a626f")
    fig.savefig(out / "百步配对对照.png", dpi=165)
    plt.close(fig)


def plot_spectra(arms, spatial, out):
    fig, axs = plt.subplots(2, 2, figsize=(11.3, 8.1), sharex=True)
    fig.subplots_adjust(left=.105, right=.97, top=.80, bottom=.14, hspace=.34, wspace=.24)
    fig.text(.065, .93, "在相同 CFD 快照上比较三维速度能谱", size=21, color="#193547")
    fig.text(.065, .878, "黑线为 CFD，蓝色为冻结组，橙色为解冻组。百步面板中实线为平均场能谱，虚线为单成员能谱的平均值。",
             size=11, color="#49616f")
    key = "shell_energy_m2_s2"
    for i, (case, label) in enumerate(CASES.items()):
        oracle = spatial["cases"][case]
        for col in range(2):
            ax = axs[i, col]
            targets = arms["frozen"]["cases"][case]
            edges = np.asarray(oracle["k_edges_rad_m"] if col == 0 else targets["k_edges_rad_m"])
            freq = (edges[1:] + edges[:-1]) / 2
            truth = oracle["truth_energy"] if col == 0 else targets["pooled"]["100"]["energy"]["truth"]
            ax.semilogy(freq, truth[key], color="#1b313a", linewidth=2.4, label="CFD")
            for arm in ("frozen", "joint"):
                if col == 0:
                    curves = [(oracle[arm]["energy"][key], "-")]
                else:
                    energy = arms[arm]["cases"][case]["pooled"]["100"]["energy"]
                    curves = [(energy["mean_field"][key], "-"), (energy["mean_members"][key], "--")]
                for curve, style in curves:
                    ax.semilogy(freq, curve, style, color=COLORS[arm], linewidth=1.55,
                                label=METHODS[arm] if style == "-" else None)
            ax.set_title(label + ("   ·   G51 同帧重构" if col == 0 else "   ·   Stage 2 百步预测"), loc="left")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"1e{int(round(np.log10(v)))}"))
            ax.grid(axis="y", color="#dce5e7")
            ax.spines[["top", "right"]].set_visible(False)
            if col == 0:
                ax.set_ylabel("壳内比动能（m²/s²）")
            if i == 1:
                ax.set_xlabel("三维径向波数（rad/m）")
    fig.text(.075, .044, "左列每工况 149 帧，右列每工况 3 个百步目标。流体域逐分量空间去均值，三维 Hann 窗，48 个径向波数壳。",
             size=10.6, color="#49616f")
    fig.savefig(out / "空间与百步能谱.png", dpi=165)
    plt.close(fig)


def report(root, out):
    arms = {k: read(root / "eval" / k / "summary.json") for k in METHODS}
    spatial = read(root / "spatial/summary.json")
    parent = read(root / "source/report.json")
    design = read(root / "comparison_design.json")
    before = read(root / "frozen/completed.json")
    after = read(root / "joint/completed.json")
    hardware = read(root / "hardware.json")["selected"]
    for key in ("counts", "window_order_sha256", "updates", "windows_seen"):
        assert before[key] == after[key], key
    assert before["counts"] == {"re300k": 1244, "re3m": 1994}
    assert before["gradient_audit"]["nonzero_grad_stage1"] == []
    assert after["gradient_audit"]["nonzero_grad_stage1"] == ["encoder.to_latent.weight", "encoder.to_latent.bias"]
    assert all(n > 0 for n in after["gradient_audit"]["physical_only_projection_grad_l2"])
    assert spatial["complete"] and not spatial["blind_used"]
    h100 = {arm: result["cases"]["re500k"]["pooled"]["100"]["scores"] for arm, result in arms.items()}
    joint_worse = all(
        arms["joint"]["cases"][case]["pooled"]["100"]["scores"][metric]
        > arms["frozen"]["cases"][case]["pooled"]["100"]["scores"][metric]
        for case in CASES for metric in (VEL, PRESSURE, WALL)
    )
    lines = [
        "# 冻结与解冻编码器末层的配对训练", "",
        ("两个开发工况上，开放末端投影后，百步速度、压力和圆柱侧壁法向速度误差均升高。"
         if joint_worse else "两工况的配对误差见下表。")
        + f"在 Re = 50 万，百步压力 RMSE 由续训前的 {h100['parent'][PRESSURE]:.2f} Pa，"
        f"变为冻结续训的 {h100['frozen'][PRESSURE]:.2f} Pa 和联合续训的 {h100['joint'][PRESSURE]:.2f} Pa。", "",
        "两组从同一个 G51 编解码器和 v2 时序权重出发。在 Re = 30 万、300 万的训练轨迹上做四步可微滚动。"
        "两组使用相同预测目标、样本顺序和噪声。联合组额外允许预测损失更新编码器末端的 1×1×1 潜场投影；解码器始终冻结。", "",
        f"每组遍历 {before['windows_seen']:,} 个窗口，完成 {before['updates']} 次更新。实测选中批量 {hardware['batch']}，"
        f"冻结组整轮 {before['seconds']:.1f} 秒、{before['windows_per_second']:.2f} 窗口/秒，"
        f"联合组 {after['seconds']:.1f} 秒、{after['windows_per_second']:.2f} 窗口/秒；"
        f"峰值张量显存分别为 {before['peak_gib']:.1f}、{after['peak_gib']:.1f} GiB。"
        "两组均保留原 G51 编码的未来潜场作为监督目标。从真实 CFD 计算并共享的特征位于冻结前缀的末端；四帧历史经各自当前的投影和归一化重新编码。", "",
        "开发集每个工况取一条轨迹的三个重叠起点，每起点 16 个成员。各组用本组编码器得到四帧历史；"
        "逐成员解码，扣除按 0.95 的时距次幂衰减的起报帧重构误差，再取集合平均。Re = 10 万保留盲测。", "",
        "![压力、近壁与波动动能分时距对照](百步配对对照.png)", "",
        "## 百步预测", "",
        "| 工况 | 模型 | 速度向量 RMSE（m/s）| 压力 RMSE（Pa）| 首层速度 RMSE（m/s）| 侧壁法向 RMSE（m/s）|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for case, label in CASES.items():
        baselines = parent["evaluation"]
        methods = [(name, baselines[key]["cases"][case]["100"]) for key, name in (("hold", "末帧保持"), ("damped", "衰减外推"))]
        methods += [(name, arms[arm]["cases"][case]["pooled"]["100"]["scores"]) for arm, name in METHODS.items()]
        for name, scores in methods:
            lines.append(f"| {label} | {name} | {scores[VEL]:.5f} | {scores[PRESSURE]:.4f} | {scores[SHELL]:.5f} | {scores[WALL]:.5f} |")
    lines.extend(["", "### 各起点的配对变化", "",
                  "下表取联合组减去冻结组的百步误差。负值表示解冻后误差降低。同一工况的三个起点共享轨迹并且时间窗重叠。", "",
                  "| 工况 | 起报帧 | 速度变化（m/s） | 压力变化（Pa） | 侧壁法向变化（m/s） |",
                  "|---|---:|---:|---:|---:|"])
    for case, label in CASES.items():
        for issue in design["development"]["cases"][case]:
            records = [read(root / "eval" / arm / case / f"issue{issue}.json") for arm in METHODS]
            for key in ("issue", "history_steps", "history_sha256", "target_sha256"):
                assert records[0][key] == records[1][key] == records[2][key], key
            base, joint = [r["leads"]["100"]["scores"] for r in records[1:]]
            diff = [joint[k] - base[k] for k in (VEL, PRESSURE, WALL)]
            lines.append(f"| {label} | {issue} | {diff[0]:+.5f} | {diff[1]:+.4f} | {diff[2]:+.5f} |")
    lines.extend(["", "## 百步物理能量", "",
                  "下列比值以同一时距、同一起点的 CFD 为分母。总比动能在整个流体域取平均。"
                  "波动比动能先减去该快照各分量的流体域均值。成员能量先逐成员计算再平均。"
                  "三维谱在流体域去均值、固体置零，使用三维 Hann 窗与窗功率修正，按 48 个径向波数壳汇总。", "",
                  "| 工况 | 模型 | 平均场总动能 | 成员平均总动能 | 平均场波动动能 | 成员平均波动动能 | 平均场 ≤4 格短波能量 |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for case, label in CASES.items():
        for arm, name in METHODS.items():
            row = arms[arm]["cases"][case]["pooled"]["100"]
            ratios = [ratio(row, field, kind) for kind in (KINETIC, FLUCT) for field in ("mean_field", "mean_members")]
            ratios.append(row["energy"]["mean_field"]["band_energy_m2_s2"][-1] / row["energy"]["truth"]["band_energy_m2_s2"][-1])
            lines.append(f"| {label} | {name} | " + " | ".join(f"{v:.4f}" for v in ratios) + " |")
    lines.extend(["", "![三维速度能谱的同帧和百步对照](空间与百步能谱.png)"])
    lines.extend(["", "## 同帧空间精度", "",
                  "每工况 149 个连续的原生 CFD 帧。Re = 4 万取第 753–901 帧，Re = 50 万取第 1053–1201 帧。各自同帧编码，采用真实六维背景量解码。", "",
                  "| 工况 | 编码器 | 速度向量 RMSE（m/s）| 压力 RMSE（Pa）| 近壁首层速度 RMSE（m/s）| 侧壁法向 RMSE（m/s）| 总动能 / CFD | 波动动能 / CFD |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for case, label in CASES.items():
        for arm in ("frozen", "joint"):
            entry = spatial["cases"][case][arm]
            s, e = entry["rmse_si"], entry["energy_ratios_to_cfd"]
            lines.append(f"| {label} | {METHODS[arm]} | {s[VEL]:.5f} | {s[PRESSURE]:.4f} | {s[SHELL]:.5f} | {s[WALL]:.5f} | {e[KINETIC]:.5f} | {e[FLUCT]:.5f} |")
    lines.extend(["", "### 解释范围", "",
                  "本实验直接衡量这一次训练中开放末端投影参数的效果。两组共享原 G51 的未来潜场标签，"
                  "同一时距的比较复用六个固定起点和十六个成员。单一训练种子、每个工况一条轨迹及一次完整遍历，"
                  "限定了对其他训练预算、独立初值及更大解冻范围的推断。", "",
                  "## 原始证据", "",
                  f"[预设配对设计]({root}/comparison_design.json) · [起始权重指纹]({root}/source/identity.json) · "
                  f"[硬件吞吐实测]({root}/hardware.json) · [冻结组训练]({root}/frozen/completed.json) · [联合组训练]({root}/joint/completed.json) · "
                  f"[冻结组开发评分]({root}/eval/frozen/summary.json) · [联合组开发评分]({root}/eval/joint/summary.json) · "
                  f"[同帧空间评分]({root}/spatial/summary.json)"])
    plot(arms, out)
    plot_spectra(arms, spatial, out)
    (out / "实验结果.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/model/g53_encoder_pair"))
    parser.add_argument("--output", type=Path, default=PROJECT / "artifacts/g53_encoder_pair")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report(args.root.resolve(), args.output)
