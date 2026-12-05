"""Report the registered G55 joint fine-tuning monitor and six-origin confirmation."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from report_g53_encoder_pair import CASES, FLUCT, KINETIC, PRESSURE, PROJECT, SHELL, VEL, WALL, read


ROOT = Path("/root/autodl-tmp/model/g55_joint_convergence")
OUT = PROJECT / "artifacts/full_encoder_joint"
TITLE = "联合续训收敛"
CASECOLOR = {"re40k": "#126689", "re500k": "#b35833"}
FAMILIES = {"field": "速度与压力", "near_wall": "近壁", "energy": "物理能量",
            "spectrum": "三维谱", "probability": "集合概率", "spatial": "同帧重构"}


def confirmation(root, epoch):
    path = root / "confirm" / f"epoch{epoch:04d}" / "summary.json"
    if path.exists() or epoch > 1:
        result = read(path)
        assert result["identity"]["panel"] == "confirm" and result["identity"]["epoch"] == epoch
        spatial = {case: data["metrics"] for case, data in result["spatial"].items()}
    elif epoch == 0:
        source = root.parent / "g53_encoder_pair"
        path = source / "eval/parent/summary.json"
        result = read(path)
        spatial = {case: data["frozen"] for case, data in read(source / "spatial/summary.json")["cases"].items()}
    else:
        source = root.parent / "g55_end_to_end"
        path = source / "eval/joint/summary.json"
        result = read(path)
        spatial = {case: data["metrics"] for case, data in read(source / "spatial/joint/summary.json")["cases"].items()}
    assert result["completed"] and not result["identity"]["blind_used"]
    assert result["identity"]["seeds"] == list(range(9100, 9116))
    for case, origins in (("re40k", [752, 776, 801]), ("re500k", [1052, 1076, 1101])):
        assert result["cases"][case]["origins"] == origins and spatial[case]["frames"] == 149
    return result, spatial, path


def table(labels):
    return ["| " + " | ".join(labels) + " |", "|---|---|" + "---:|" * (len(labels) - 2)]


def table_row(case, model, vals):
    return "| " + " | ".join([case, model, *["—" if v is None else f"{v:.5g}" for v in vals]]) + " |"


def draw(rows, monitors, selected, path):
    plt.rcParams.update({"font.family": ["WenQuanYi Zen Hei", "DejaVu Sans"], "axes.unicode_minus": False})
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6))
    fig.subplots_adjust(top=.845, bottom=.105, left=.094, right=.97, hspace=.49, wspace=.24)
    fig.text(.075, .948, "联合训练的逐轮表现", size=22, color="#193547")
    fig.text(.075, .897, "同一开发起点和同一组 16 个成员种子。虚线标出验证选中的联合训练轮次。", size=11.5, color="#4a626f")
    epochs = [r["epoch"] for r in rows]
    ax_loss, ax_score, ax_pressure, ax_short = axes.flat
    measured = [r for r in rows if r["mean_train_loss"] is not None]
    ax_loss.plot([r["epoch"] for r in measured], [r["mean_train_loss"] for r in measured],
                 color="#835157", marker=".", linewidth=1.7)
    ax_score.plot(epochs, [r["score"] for r in rows], color="#3d6260", marker=".", linewidth=1.7)
    for case, label in CASES.items():
        h100 = [m["cases"][case]["pooled"]["100"] for m in monitors]
        ax_pressure.plot(epochs, [c["scores"][PRESSURE] for c in h100], label=label,
                         color=CASECOLOR[case], marker=".", linewidth=1.65)
        ax_short.plot(epochs, [c["energy_ratios_to_cfd"]["mean_field"]["short_band"] for c in h100],
                      color=CASECOLOR[case], marker=".", linewidth=1.65)
    ax_pressure.set_yscale("log")
    ax_short.set_yscale("log")
    ax_short.axhline(1, color="#697a83", linestyle=":", linewidth=1)
    ax_pressure.legend(frameon=False, fontsize=9, ncol=2)
    for ax, title in zip(axes.flat, ("整轮训练损失", "验证综合分数（越低越好）",
                                     "百步压力 RMSE（Pa，对数轴）", "百步平均场短波能量 / CFD（对数轴）")):
        ax.set_title(title, fontsize=12, loc="left")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", color="#e2e9eb")
        ax.spines[["top", "right"]].set_visible(False)
        ax.axvline(selected, color="#8b7b68", linestyle="--", linewidth=1)
    for ax in axes[1]:
        ax.set_xlabel("联合训练轮次")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def report(root, out):
    protocol = root / "protocol.json"
    protocol_data = read(protocol)
    if protocol_data["confirmation"]["blind_used"]:
        raise ValueError("A blind result cannot be used for the convergence report")
    done = read(root / "completed.json")
    selected, last = done["selected_epoch"], done["last_epoch"]
    rows = read(root / "history.json")["rows"]
    assert rows and rows[-1]["epoch"] == last
    assert list(range(1, last + 1)) == [r["epoch"] for r in rows if r["epoch"] > 0]
    assert selected in [r["epoch"] for r in rows]
    source = Path(protocol_data["source"])
    original = read(source / "completed.json")
    original_schedule = read(source.parent / "hardware.json")["schedule"]
    training = {r["epoch"]: read(root / f"epoch{r['epoch']:04d}/joint/completed.json") for r in rows}
    replay_path = root / "epoch0001/joint/replay_check.json"
    replay = read(replay_path)
    for key in ("codec_sha256", "forecaster_sha256"):
        assert training[1][key] == original[key]
    original_loss = original["mean_loss"]["total"]
    replay_loss = training[1]["mean_loss"]["total"]
    audit = replay["mean_loss_comparison"]["total"]
    assert (original_loss, replay_loss) == (audit["original"], audit["replay"])
    # The controller records the replay's average; the public epoch-1 model is the original.
    rows = [dict(r, mean_train_loss=original_loss) if r["epoch"] == 1 else r for r in rows]
    monitors = [read(root / "monitor" / f"epoch{r['epoch']:04d}" / "summary.json") for r in rows]
    assert all(m["completed"] and m["identity"]["panel"] == "monitor" for m in monitors)
    labels = {0: "续训前", 1: "第 1 轮"}
    labels[selected] = f"第 {selected} 轮（验证选中）" if selected else "续训前（验证选中）"
    if last != selected and (root / "confirm" / f"epoch{last:04d}/summary.json").exists():
        labels[last] = f"第 {last} 轮（末轮）"
    reports = {epoch: confirmation(root, epoch) for epoch in labels}
    for case in CASES:
        reference = reports[0][0]["cases"][case]["pooled"]["100"]["energy"]["truth"]
        for forecast, _, _ in reports.values():
            current = forecast["cases"][case]["pooled"]["100"]["energy"]["truth"]
            np.testing.assert_allclose(current["shell_energy_m2_s2"], reference["shell_energy_m2_s2"],
                                       rtol=1e-10, atol=1e-15)

    out.mkdir(parents=True, exist_ok=True)
    image = out / f"{TITLE}.png"
    draw(rows, monitors, selected, image)
    plateau = "验证分数满足登记的平台条件。" if done["stable_plateau"] else "验证分数尚未满足登记的平台条件。"
    selected_row = next(r for r in rows if r["epoch"] == selected)
    lines = ["# 联合续训收敛评估", "",
             f"共完成 {last} 轮联合训练，每轮覆盖 Re = 30 万与 300 万的 3,238 个窗口、135 次参数更新。"
             f"验证选中第 {selected} 轮，综合分数为 {selected_row['score']:.5g}。{plateau}",
             "", f"![逐轮训练与百步监测曲线]({image.name})", "",
             "## 逐轮验证", "",
             "Re = 4 万和 50 万各用一个固定开发起点，索引分别为 641、941。"
             "每次使用四帧历史、16 个固定成员，记录第 10、45、100 步的预测以及每工况三个时刻的同帧重构。"
             "选轮取第 45、100 步，两个工况与两个时距等权。六组指标分别除以第 1 轮的对应指标，再取等权几何平均。"
             "下表的学习率倍率作用于编解码器和时序模型，各自起始学习率为 2×10⁻⁶ 与 2×10⁻⁵。", "",
             "| 轮次 | 学习率倍率 | 整轮训练损失 | 验证综合分数 |",
             "|---:|---:|---:|---:|"]
    for r in rows:
        loss = "—" if r["mean_train_loss"] is None else f"{r['mean_train_loss']:.6g}"
        factor = "—" if r["lr_factor"] is None else f"{r['lr_factor']:.3g}"
        lines.append(f"| {r['epoch']} | {factor} | {loss} | {r['score']:.5g} |")
    lines += ["", "第 1 轮曲线和上表取原始 G55 联合组训练记录。原始整轮平均损失为 "
              f"{original_loss:.7f}，恢复 AdamW 动量时重放第一轮的整轮平均损失为 {replay_loss:.7f}。"
              "控制器历史保留重放值。续训从原始编解码器与时序权重起步，两个文件的 SHA-256 均与原始正式检查点一致。"
              "原始运行结束时已删除优化器快照，第 2 轮使用第一轮数值重放得到的近似 AdamW 一阶与二阶动量。"
              "重放所得权重与正式权重的最大绝对差，编解码器为 "
              f"{replay['codec']['max_abs']:.3g}，时序模型为 {replay['forecaster']['max_abs']:.3g}。"
              f"[优化器恢复核验]({replay_path}) · [原训练记录]({source/'completed.json'})", "",
              "### 逐轮硬件配置", "",
              "各轮有效批量均为 24，末批 22。编码前向、编码反向与解码列表示每次上卡计算的块大小。"
              "峰值来自该进程的 PyTorch 显存分配统计。", "",
              "| 阶段 | 编码前向 | 编码反向 | 解码 | 解码激活重计算 | 训练耗时（分） | 峰值显存（GiB） |",
              "|---|---:|---:|---:|---|---:|---:|"]
    hardware = [("第 1 轮原始训练", original, original_schedule)]
    for epoch, item in training.items():
        schedule = item["source_identity"]["schedule"]
        if "memory_schedule" in item:
            assert item["memory_schedule"] == schedule
        hardware.append(("第 1 轮优化器重放" if epoch == 1 else f"第 {epoch} 轮", item, schedule))
    for stage, item, schedule in hardware:
        checkpointing = "开启" if schedule["checkpoint_decoder"] else "关闭"
        lines.append(f"| {stage} | {schedule['enc_forward']} | {schedule['enc_backward']} | "
                     f"{schedule['decode']} | {checkpointing} | {item['seconds']/60:.2f} | {item['peak_gib']:.2f} |")
    lines += ["", "### 平台判定", "",
              "同一学习率下使用三轮滑动中位数，连续四次没有超过 2% 的改善后，"
              "在不高于初始学习率 0.1 倍时检查最近两组各三轮的中位数。"
              "综合中位数变化须在 5% 内，各分项中位数变化须在 10% 内，最近三轮的最高与最低综合分数比须在 1.08 以内。", "",
              "| 指标 | 选中轮 / 第 1 轮 | 末轮 / 第 1 轮 | 最近两组三轮中位数相对变化 |",
              "|---|---:|---:|---:|"]
    changes = done.get("last_rule", {}).get("median_relative_changes", {})
    for key, lab in {"score": "综合分数", **FAMILIES}.items():
        picked, end = (r["score"] if key == "score" else r["components"][key] for r in (selected_row, rows[-1]))
        change = f"{changes[key]:+.2%}" if key in changes else "—"
        lines.append(f"| {lab} | {picked:.4f} | {end:.4f} | {change} |")
    span = done.get("last_rule", {}).get("latest_score_span")
    if span is not None:
        lines.extend(["", f"末三轮最高分与最低分之比为 {1+span:.4f}。"])
    lines += ["", "## 六起点百步确认", "",
              "以下起点与选轮起点在时间上分开。每个工况来自一条开发轨迹，三个相互重叠的起点共同汇总。"
              "Re = 4 万的 100 个原生时间步对应 5.0 秒，Re = 50 万对应 1.5 秒。"
              "逐成员解码后按同一规则校正起报残差，再对 16 个成员取平均。"
              "速度、压力、首层与侧壁按集合平均场计算 RMSE。能量评分与 CRPS 使用每个体素的 16 个成员。", ""]
    lines += table(["工况", "模型", "速度（m/s）", "压力（Pa）", "首层速度（m/s）", "侧壁法向（m/s）",
                    "公平速度 Energy Score（m/s）", "公平压力 CRPS（Pa）"])
    for case, case_label in CASES.items():
        hold = reports[0][0]["cases"][case]["pooled"]["100"]["hold"]
        lines.append(table_row(case_label, "末帧保持", [hold[k] for k in (VEL, PRESSURE, SHELL, WALL)] + [None, None]))
        for epoch, (forecast, _, _) in reports.items():
            cell = forecast["cases"][case]["pooled"]["100"]
            s, p = cell["scores"], cell["probability"]
            lines.append(table_row(case_label, labels[epoch], [s[k] for k in (VEL, PRESSURE, SHELL, WALL)]
                                   + [p["fair_velocity_energy_m_s"], p["fair_pressure_crps_pa"]]))
    lines += ["", "### 百步流体域能量与三维波数谱", "",
              "能量除以相同起点、相同时距的 CFD 能量，比值 1 表示一致。波动比动能逐帧扣除流体域空间均值。"
              "成员列先对每个成员计算能量再取平均。能谱使用固定固体掩码、三维 Hann 窗和窗功率校正，"
              "分为 48 个径向波数壳。全谱误差为壳能量绝对差之和除以 CFD 谱能量之和。", ""]
    lines += table(["工况", "模型", "平均场总能量比", "成员总能量比", "平均场波动能量比", "成员波动能量比",
                    "平均场 ≤4 格波段比", "平均场全谱误差", "成员平均谱误差"])
    for case, case_label in CASES.items():
        h = reports[0][0]["cases"][case]["pooled"]["100"]["energy_ratios_to_cfd"]["hold"]
        lines.append(table_row(case_label, "末帧保持", [h["kinetic"], None, h["fluctuation"], None,
                                                    h["short_band"], h["relative_spectral_l1"], None]))
        for epoch, (forecast, _, _) in reports.items():
            e = forecast["cases"][case]["pooled"]["100"]["energy_ratios_to_cfd"]
            m, a = e["mean_field"], e["mean_members"]
            lines.append(table_row(case_label, labels[epoch], [m["kinetic"], a["kinetic"], m["fluctuation"],
                                   a["fluctuation"], m["short_band"], m["relative_spectral_l1"], a["relative_spectral_l1"]]))
    lines += ["", "### 298 帧同帧重构评分", "",
              "同帧重构使用目标帧自身的背景统计量。两个工况分别覆盖原生帧 753–901、1053–1201，各 149 帧。", ""]
    lines += table(["工况", "模型", "速度（m/s）", "压力（Pa）", "首层速度（m/s）", "侧壁法向（m/s）",
                    "总能量比", "波动能量比", "≤4 格波段比"])
    for case, case_label in CASES.items():
        for epoch, (_, spatial, _) in reports.items():
            s, e = spatial[case]["rmse_si"], spatial[case]["energy_ratios_to_cfd"]
            lines.append(table_row(case_label, labels[epoch], [s[k] for k in (VEL, PRESSURE, SHELL, WALL)]
                                   + [e[KINETIC], e[FLUCT], e["lambda_le_4_cells"]]))
    lines += ["", "每工况只有一条独立开发轨迹，本次使用一个训练种子。Re = 10 万继续保留作盲测。",
              "", "## 记录", "", f"- [收敛判据]({protocol})", f"- [逐轮分项]({root/'history.json'})",
              f"- [停止记录]({root/'completed.json'})"]
    for epoch, (_, _, path) in reports.items():
        lines.append(f"- [{labels[epoch]}六起点评分]({path})")
    result_path = out / f"{TITLE}.md"
    result_path.write_text("\n".join(lines) + "\n", encoding="utf8")
    return result_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    print(report(args.root, args.out))
