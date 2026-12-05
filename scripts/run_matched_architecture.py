"""Run the V1.3.2 normalization × readout comparison at a fixed training and evaluation budget."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import fcntl
import math
from pathlib import Path
import subprocess
import sys

from flow3d.data.stage1_sources import PROJECT_SOURCES
from scripts.run_architecture_probe_pipeline import DEV_CASES, TRAIN_CASES, read, write
from stage1.io.checkpoint import sha256_file, sha256_json
from scripts.train_matched_stage1 import ARMS, SUPPORTED_ARMS


SCRIPTS = Path(__file__).resolve().parent
DIAGRAM = SCRIPTS.parent / "docs/FlowWorld3D_V1_3_2_技术路线修订版.drawio"
METRICS = ("velocity_vector_rmse_m_s", "pressure_rmse_pa", "first_shell_velocity_vector_rmse_m_s")
HEAD_PAIR = ("rms_b", "rms_b_expanded")
WALL_METRIC = "wall_normal_velocity_rmse_m_s"
LABEL = {"gn_a": "GroupNorm + Head-A", "rms_a": "RMSNorm + Head-A",
         "gn_b": "GroupNorm + Curl", "rms_b": "RMSNorm + Curl", "rms_b_expanded": "RMSNorm + 扩展 Head-B"}


def protocol(comparison="original"):
    plan = {
        "format": "flow3d.matched_architecture.v1", "design_sha256": sha256_file(DIAGRAM),
        "arms": {k: list(v) for k, v in ARMS.items()},
        "stage1": {"epochs": 60, "training_frames": 90, "seed": 42, "learning_rate": 2e-4,
                   "reconstruction": "equal velocity-vector and pressure terms per fluid voxel",
                   "joint_probe_weight": .01, "arm_specific_loss_weights": 0,
                   "initialization": "from scratch with identical backbone, probe and initial readout kernels",
                   "batch_selection": "fastest common batch over full epochs in the four-arm training preflight",
                   "freeze": "final epoch", "readout_b": "curl(vector potential) plus normalized pressure"},
        "stage2": {"epochs": 6, "seed": 42, "batch_size": 2, "history": 4, "target_steps": 2,
                   "training_windows": 90, "training_cases": list(TRAIN_CASES),
                   "forecaster": "same conditional FM with pretrained frozen CLIP in each arm"},
        "development_cases": list(DEV_CASES), "history_frames": 4, "h10_start_indices": [0, 14, 28],
        "long_rollout_start": 0, "secondary_horizons": [20, 45], "member_seed": 9100, "nfe": 4,
        "primary_comparison": "per-case H10 velocity-vector and pressure RMSE, plus same-frame reconstruction; "
                              "compare the four arms on exactly the same observations and SI masks",
        "decision": "report metric-specific winners; declare an across-case winner only if one arm is no worse "
                    "than all other arms in both H10 and reconstruction in velocity, pressure and near-wall speed "
                    "on both public cases. No replacement of a locked model or blind scoring.",
        "data_limits": "one trajectory per public regime, one initialization, native physical timesteps",
    }
    if comparison == "head-b":
        plan.update(
            format="flow3d.matched-head-pair.v1",
            arms={arm: list(SUPPORTED_ARMS[arm]) for arm in HEAD_PAIR},
            velocity_branches={"rms_b": ["curl(A)"], "rms_b_expanded": ["curl(A)", "grad(phi)", "learned_mean"]},
            primary_metrics=[*METRICS, WALL_METRIC],
            primary_comparison="Per development case, paired same-frame reconstruction over all 50 frames and H10 over three issue windows.",
            decision="Report a joint winner only if it minimizes all four reconstruction and H10 errors on both public trajectories. Report ties or trade-offs explicitly.",
            sidewall="Use the same fluid-side circular wall quadrature on prediction and CFD. Pool squared local normal-velocity errors over frames. Signed and absolute fluxes are diagnostics.",
            data_limits="One initialization and one correlated trajectory per public case. The same development data informed G19. Re=100000 remains reserved.",
        )
        plan["stage1"].update(
            readout_b="Both use the same six SI statistics. The expanded head adds grad(phi) and a learned uniform velocity to curl(A).",
            initialization="Same backbone, probe, vector-potential and pressure kernels. The expanded head starts with zero optional projections.",
            batch_selection="Fastest common batch by sum of both measured epoch times on the current machine.",
        )
    elif comparison != "original":
        raise ValueError(f"unknown comparison {comparison}")
    return plan


def call(script, args, log):
    print(f"{log.parent.name}/{log.stem}", flush=True)
    with log.open("a", encoding="utf-8") as stream:
        subprocess.run([sys.executable, "-u", str(SCRIPTS/script), *map(str, args)], check=True,
                       stdout=stream, stderr=subprocess.STDOUT)


def train_and_evaluate(root, run, weights, comparison="original"):
    pair = comparison == "head-b"
    arm_names = HEAD_PAIR if pair else tuple(ARMS)
    bench = run/"benchmark.json"
    if not bench.is_file():
        flags = ["--arms", *arm_names] if pair else []
        call("benchmark_matched_stage1.py", ["--archive-root", root, "--output", bench, *flags], run/"benchmark.log")
    batch_size = common_batch(read(bench), arm_names) if pair else read(bench)["selected_batch"]
    for arm in arm_names:
        directory = run/arm
        directory.mkdir(exist_ok=True)
        if not (directory/"stage1_evidence.json").is_file():
            resume = ["--resume"] if (directory/"stage1_protocol.json").is_file() else []
            call("train_matched_stage1.py", ["--archive-root", root, "--output", directory, "--arm", arm,
                 "--epochs", 60, "--batch-size", batch_size, *resume], directory/"stage1.log")
    for arm in arm_names:
        directory = run/arm
        args = ["--archive-root", root, "--arm-dir", directory, "--clip-weights", weights]
        if not (directory/"dynamics/training_summary.json").is_file():
            call("train_matched_dynamics.py", [*args, "--epochs", 6], directory/"dynamics.log")
        if not (directory/"development/verification.json").is_file():
            call("evaluate_matched_stage1.py", [*args, *(["--compare-wall"] if pair else [])], directory/"development.log")


def common_batch(bench, arms):
    times = {}
    for size, records in bench["compared"].items():
        if set(records) == set(arms) and all(math.isfinite(r.get("seconds", 0)) and r.get("seconds", 0) > 0
                                             for r in records.values()):
            times[int(size)] = sum(r["seconds"] for r in records.values())
        elif set(records).difference(arms):
            raise ValueError("benchmark contains an arm outside this head comparison")
    selected = bench["selected_batch"]
    if not times or selected not in times or times[selected] != min(times.values()):
        raise ValueError("selected batch was not fastest in a complete timing of both registered heads")
    return selected


def verify_preflight(path):
    from scripts.check_matched_head_pair import OUTPUTS

    report = read(path)
    sources = read(PROJECT_SOURCES)
    initial = report["initialization"]
    if (report["format"] != "flow3d.matched-head-pair-preflight.v1" or report["optimizer_updates"] != 0
            or report["trained_selection_result"] is not None or report["blind_trajectory_used"] is not False
            or report["initializer_seed"] != 42 or set(initial) != set(HEAD_PAIR)
            or report["registered_plan_sha256"] != sources["registration_sha256"]
            or {k: v["model_sha256"] for k, v in initial.items()} != report["final_model_sha256"]):
        raise ValueError("invalid zero-update matched-head preflight")
    for key in ("backbone_and_probe_sha256", "readout_kernels_sha256"):
        if initial[HEAD_PAIR[0]][key] != initial[HEAD_PAIR[1]][key]:
            raise ValueError("pair does not share initial backbone, probe and readout kernels")
    if sorted(f["filename"] for f in report["frames"]) != sorted(sources["stage1"]):
        raise ValueError("preflight did not check each registered Stage 1 source")
    for frame in report["frames"]:
        source = sources["stage1"][frame["filename"]]
        if frame["source_sha256"] != source["sha256"] or frame["ancestor"] != source["ancestor_id"]:
            raise ValueError("preflight CFD source differs from registration")
        if set(frame["modes"]) != {"fp32", "bf16_amp"}:
            raise ValueError("expected FP32 and training-precision CUDA BF16 preflight")
        for mode in frame["modes"].values():
            if (set(mode["exact_equal_outputs"]) != set(OUTPUTS) or set(mode["arms"]) != set(HEAD_PAIR)
                    or len({a["outputs_sha256"] for a in mode["arms"].values()}) != 1):
                raise ValueError("initial outputs differ across matched heads")
            for arm, output in mode["arms"].items():
                groups = output["gradient_norms"]
                required = {"enstrophy": ("encoder_stem_weight", "probe_head_weight"),
                            "spectrum": ("encoder_stem_weight", "probe_head_weight")}
                if arm == "rms_b_expanded":
                    required["reconstruction"] = ("phi_kernel", "mean_weight", "mean_bias")
                if any(not math.isfinite(groups[k][v]) or groups[k][v] <= 0 for k in required for v in required[k]):
                    raise ValueError("missing positive reconstruction or probe gradient")
    return report


def history_signature(row):
    return [(o["history_steps"], o["issue_s"], o["issue_ctu"],
             [(x["lead"], x["target_step"], x["target_s"], x["target_ctu"], x["persistence"]) for x in o["leads"]])
            for o in row["origins"]]


def wall_reference_signature(row):
    """Reconcile the comparison metrics against the per-frame CFD targets and physical clocks."""
    from scripts.check_candidate_development import pooled, pool_paired_wall

    frames = row["reconstruction_frames"]
    clocks = ("target_step", "target_s", "target_ctu")
    reference_keys = ("method", "normal_orientation", "azimuth_samples", "spanwise_slabs", "surface_area_m2",
                      "reference_signed_flux_m3_s", "reference_absolute_flux_m3_s")
    if len(frames) != 50 or any(not all(b[k] > a[k] for a, b in zip(frames, frames[1:])) for k in clocks):
        raise ValueError("missing reconstruction frames or invalid CFD target clocks")

    def clock(r):
        return tuple(r[k] for k in clocks)

    def reference(flux):
        return tuple(flux[k] for k in reference_keys)

    def check_target(record, index, lead):
        flux, baseline = record["cylinder_wall_flux"], record["persistence_cylinder_wall_flux"]
        target = frames[index]
        if (record["lead"] != lead or clock(record) != clock(target)
                or reference(flux) != reference(target["cylinder_wall_flux"]) or reference(baseline) != reference(flux)
                or record["forecast"][WALL_METRIC] != flux["normal_velocity_rmse_m_s"]
                or record["persistence"][WALL_METRIC] != baseline["normal_velocity_rmse_m_s"]):
            raise ValueError("forecast, persistence and CFD wall records do not share a target")
        for values, wall in ((record["forecast"], flux), (record["persistence"], baseline)):
            if (wall["status"] != "estimated" or any(not math.isfinite(values[k]) or values[k] < 0
                                                     for k in (*METRICS, WALL_METRIC))
                    or not math.isfinite(wall["signed_flux_m3_s"]) or not math.isfinite(wall["absolute_flux_m3_s"])
                    or wall["absolute_flux_m3_s"] + 1e-12 < abs(wall["signed_flux_m3_s"])):
                raise ValueError("invalid physical or wall forecast measure")

    h10 = []
    for start, origin in zip((0, 14, 28), row["origins"], strict=True):
        history = frames[start:start + 4]
        if (origin["history_steps"] != [f["target_step"] for f in history]
                or (origin["issue_step"], origin["issue_s"], origin["issue_ctu"]) != clock(history[-1])
                or len(origin["leads"]) != 10):
            raise ValueError("matched wall forecast started from a different CFD history")
        for lead, prediction in enumerate(origin["leads"], 1):
            if clock(prediction) != clock(frames[start + 3 + lead]) or prediction["lead"] != lead:
                raise ValueError("matched wall forecast has a shifted target clock")
        h10.append(origin["leads"][-1])
        check_target(h10[-1], start + 13, 10)
    long = row["long_rollout"]
    if (any(long[k] != row["origins"][0][k] for k in ("history_steps", "issue_step", "issue_s", "issue_ctu"))
            or long["target_steps"] != [f["target_step"] for f in frames[4:49]]
            or set(long["lead_scores"]) != {"10", "20", "45"} or long["lead_scores"]["10"] != h10[0]):
        raise ValueError("long forecast does not continue the first H10 origin")
    for lead in (20, 45):
        check_target(long["lead_scores"][str(lead)], 3 + lead, lead)
    for phase, samples, metric_key, flux_key in (
        ("same_frame_reconstruction", frames, "reconstruction", "cylinder_wall_flux"),
        ("h10_forecast", h10, "forecast", "cylinder_wall_flux"),
        ("h10_persistence", h10, "persistence", "persistence_cylinder_wall_flux"),
    ):
        physical = pooled([r[metric_key] for r in samples])
        wall = pool_paired_wall([r[flux_key] for r in samples])
        expected = {**physical, WALL_METRIC: wall["normal_velocity_rmse_m_s"], "cylinder_wall_flux": wall}
        if row[phase] != expected:
            raise ValueError(f"{phase} summary differs from its paired frames")
    baselines = [(r["persistence"], r["persistence_cylinder_wall_flux"])
                 for r in (*h10, long["lead_scores"]["20"], long["lead_scores"]["45"])]
    return [(clock(f), reference(f["cylinder_wall_flux"])) for f in frames], baselines


def verify_arm(directory, arm, batch_size, codec, temporal, evaluation):
    norm, head = SUPPORTED_ARMS[arm]
    expanded = arm == "rms_b_expanded"
    if ((codec["latent_norm"], codec["head"]) != (norm, head) or codec["epochs"] != 60
            or codec["global_batch"] != batch_size or codec["seed"] != 42 or codec["train_frames"] != 90
            or codec["sample_exposures"] != 60 * 90 or codec["optimizer_updates"] != 60 * math.ceil(90 / batch_size)
            or codec["head_config"]["use_potential_branch"] is not expanded
            or codec["head_config"]["separate_mean_potential"] is not expanded
            or codec["training_config"]["learning_rate"] != 2e-4 or codec["training_config"]["amp_dtype"] != "bf16"
            or codec["probe"]["loss_weight"] != .01 or not codec["probe"]["enabled"]):
        raise ValueError(f"invalid Stage 1 training or architecture for {arm}")
    if sha256_file(Path(codec["trained_checkpoint"])) != codec["new_checkpoint_sha256"]:
        raise ValueError(f"Stage 1 weights changed for {arm}")
    if any(weight != (1.0 if key in {"reconstruction_weight", "pressure_weight"} else 0.0)
           for key, weight in codec["loss"].items()):
        raise ValueError(f"arm-specific physical penalties differ from the registered protocol for {arm}")
    gradients = codec["gradients_from_each_supervised_loss"]
    if set(gradients) != {"enstrophy", "spectrum"} or any(
            not math.isfinite(group[key]) or group[key] <= 0 for group in gradients.values()
            for key in ("encoder_stem_grad_norm", "probe_head_grad_norm")):
        raise ValueError(f"joint physical supervision did not reach the codec for {arm}")
    order_path = directory/"train_order.json"
    frames = [row["frames"] for row in read(order_path)]
    if (sha256_file(order_path) != codec["train_order_file_sha256"] or sha256_json(frames) != codec["train_order_sha256"]
            or len(frames) != 60 or any(len(epoch) != 90 or len({tuple(f) for f in epoch}) != 90 for epoch in frames)):
        raise ValueError(f"incomplete training frame order for {arm}")
    manifest = read(directory/"cache/cache_manifest.json")
    if (temporal["stage1_original_checkpoint_sha256"] != codec["new_checkpoint_sha256"]
            or temporal["codec_sha256"] != sha256_file(directory/"cache"/manifest["checkpoint"])
            or temporal["cache_manifest_sha256"] != sha256_file(directory/"cache/cache_manifest.json")
            or temporal["checkpoint_sha256"] != sha256_file(directory/"dynamics/forecaster.pt")
            or temporal["optimizer_updates"] != 270 or temporal["train_windows"] != 90
            or temporal["effective_history_lengths"] != [4] or temporal["metadata"]["epochs"] != 6
            or temporal["metadata"]["batch_size"] != 2 or temporal["metadata"]["seed"] != 42):
        raise ValueError(f"invalid matched Stage 2 budget or weights for {arm}")
    hashes = evaluation["hashes"]
    if (hashes["forecaster_sha256"] != temporal["checkpoint_sha256"] or hashes["codec_sha256"] != temporal["codec_sha256"]
            or hashes["dynamics_summary_sha256"] != sha256_file(directory/"dynamics/training_summary.json")
            or hashes["stage1_evidence_sha256"] != sha256_file(directory/"stage1_evidence.json")
            or hashes["independent_probe_sha256"] != sha256_file(directory/"development/independent_probe.pt")
            or evaluation["arm"] != arm or evaluation["blind_trajectory_used"] is not False
            or evaluation["frozen_probe"]["training_frames"] != 100 or set(evaluation["development"]) != set(DEV_CASES)
            or set(evaluation["frozen_probe"]["training_cases"]) != set(TRAIN_CASES)
            or evaluation["sampling"]["seed_per_origin"] != 9100 or evaluation["sampling"]["ode_steps"] != 4
            or evaluation["sampling"]["start_frame_indices"] != [0, 14, 28]):
        raise ValueError(f"invalid development evidence for {arm}")
    for row in evaluation["development"].values():
        if row["frame_count"] != 50 or row["origin_count"] != 3 or row["long_rollout"]["horizon"] != 45:
            raise ValueError(f"incomplete development coverage for {arm}")


def verify_equal_training(run, arm_names=ARMS):
    reference = None
    for arm in arm_names:
        codec = read(run/arm/"stage1_evidence.json")
        fm = read(run/arm/"dynamics/training_summary.json")
        properties = {
            "initial_backbone_and_probe": codec["initialization"]["backbone_and_probe_sha256"],
            "initial_readout_kernels": codec["initialization"]["readout_kernels_sha256"],
            "stage1_split": codec["split_sha256"], "stage1_frame_order": codec["train_order_sha256"],
            "stage1_loss": codec["loss"], "stage1_probe": codec["probe"],
            "stage2_initialization": fm["initial_state_sha256"], "stage2_windows": fm["batch_schedule_sha256"],
            "stage2_data": fm["training_input_sha256"], "stage2_split": fm["source_split_sha256"],
            "text_encoder": fm["clip_weights_sha256"],
        }
        if tuple(arm_names) == HEAD_PAIR:
            properties["stage1_optimizer_and_schedule"] = {k: v for k, v in codec["training_config"].items()
                                                         if k != "save_dir"}
            properties["stage1_runtime"] = codec["runtime"]
        if reference is None:
            reference = properties
        elif properties != reference:
            raise ValueError(f"unmatched training evidence in {arm}: {[k for k in reference if properties[k] != reference[k]]}")


def write_summary(run, result, arms):
    size = result["batch_size"]
    updates = math.ceil(90 / size) * 60
    pair = tuple(arms) == HEAD_PAIR
    count = "两组" if pair else "四组"
    text = ["# " + ("纯 Curl 与扩展 Head-B 同预算开发对照" if pair else "V1.3.2 表征同预算开发对照"), "",
            f"{count}从头训练，共享骨干、probe 和四个读出通道的初始参数。Stage 1 全局批量 {size}，每组 60 轮、"
            f"{updates} 次更新，共 5400 帧次。Stage 2 在各自的冻结缓存上使用相同初值的条件 FM，"
            f"每组 6 轮、270 次更新。{count}的训练数据顺序和起报条件均已通过哈希核对。", "",
            ("扩展 Head-B 增加零初始化的标量势梯度及学习均值。两组使用相同的重构与潜空间 probe 监督。" if pair else
             "Head-A 直接读出四场，Head-B 对矢量势求 Curl 并另读出压力。两者采用相同的重构和潜空间 probe 监督。") +
            "下表按工况列出全场速度向量 RMSE（m/s）、压力 RMSE（Pa）和近壁第一层速度向量 RMSE（m/s）。"]
    for case in DEV_CASES:
        text.extend(["", f"## {case}", "",
                     "| 方案 | 重构速度 | 重构压力 | 重构近壁 | H10 速度 | H10 压力 | H10 近壁 | H45 速度 |",
                     "|---|---:|---:|---:|---:|---:|---:|---:|"])
        reference = next(iter(arms.values()))[case]
        for arm, records in arms.items():
            row = records[case]
            values = [row[phase][k] for phase in ("same_frame_reconstruction", "h10_forecast") for k in METRICS]
            values.append(row["long_rollout"]["lead_scores"]["45"]["forecast"][METRICS[0]])
            text.append(f"| {LABEL[arm]} | " + " | ".join(f"{x:.5g}" for x in values) + " |")
        baseline = [reference["h10_persistence"][k] for k in METRICS]
        baseline.append(reference["long_rollout"]["lead_scores"]["45"]["persistence"][METRICS[0]])
        text.append("| 末帧保持 | — | — | — | " + " | ".join(f"{x:.5g}" for x in baseline) + " |")
        text.append("")
        text.append("H10 汇总同一轨迹三个不重叠窗口。H20 与 H45 使用第一个窗口连续自由滚动。")
        if pair:
            text.extend(["", "| 侧壁法向速度 RMSE（m/s） | 同帧重构 | H10 | H20 | H45 |", "|---|---:|---:|---:|---:|"])
            for arm, rows in arms.items():
                row = rows[case]
                errors = [row[key][WALL_METRIC] for key in ("same_frame_reconstruction", "h10_forecast")]
                errors.extend(row["long_rollout"]["lead_scores"][k]["forecast"][WALL_METRIC] for k in ("20", "45"))
                text.append(f"| {LABEL[arm]} | " + " | ".join(f"{v:.5g}" for v in errors) + " |")
            errors = [reference["h10_persistence"][WALL_METRIC]]
            errors.extend(reference["long_rollout"]["lead_scores"][k]["persistence"][WALL_METRIC] for k in ("20", "45"))
            text.append("| 末帧保持 | — | " + " | ".join(f"{v:.5g}" for v in errors) + " |")
        text.extend(["", "同帧独立 probe 只在训练祖先上拟合。能谱一列对 16 档 log10 能谱的分箱 RMSE 取均方根。", "",
                     "| 冻结表征 | 拟能 RMSE | 能谱 RMSE |", "|---|---:|---:|"])
        for name, records in arms.items():
            probe = records[case]["frozen_probe"]
            spectrum = probe["log_spectrum_tilde"]["probe_rmse"]
            text.append(f"| {LABEL[name]} | {probe['enstrophy_tilde']['probe_rmse'][0]:.5g} | "
                        f"{math.sqrt(sum(x*x for x in spectrum) / len(spectrum)):.5g} |")
        probe = reference["frozen_probe"]
        baseline_spectrum = probe["log_spectrum_tilde"]["train_mean_rmse"]
        text.append(f"| 训练集均值 | {probe['enstrophy_tilde']['train_mean_rmse'][0]:.5g} | "
                    f"{math.sqrt(sum(x*x for x in baseline_spectrum) / len(baseline_spectrum)):.5g} |")
    winners = result["dominant_arms"]
    text.extend(["", "## 结果范围", "",
                 (f"按事先登记的跨工况、跨指标判据占优的方案为 {', '.join(winners)}。" if winners
                  else f"{count}在重构或十步预报上各有取舍。按事先登记的跨工况、跨指标判据，本轮没有全面占优的方案。"),
                 "本轮每个开发 Re 只有一个独立求解祖先，采用一个训练种子。Re=10 万保留给后续盲测。", "",
                 "[比较结果](comparison.json) · [训练协议](protocol.json) · [单卡批量实测](benchmark.json)", ""])
    (run/"summary.md").write_text("\n".join(text), encoding="utf-8")


def compare(run, comparison="original", *, archive_root=None):
    plan = protocol(comparison)
    if read(run/"protocol.json") != plan:
        raise ValueError("registered experiment differs from the requested comparison")
    pair = comparison == "head-b"
    arm_names = tuple(plan["arms"])
    bench = read(run/"benchmark.json")
    if pair:
        common_batch(bench, arm_names)
        preflight = verify_preflight(run/"preflight.json")
    arms = {}
    sources = {}
    for arm in arm_names:
        directory = run/arm
        stage1_path = directory/"stage1_evidence.json"
        stage2_path = directory/"dynamics/training_summary.json"
        eval_path = directory/"development/verification.json"
        stage1, stage2, evaluation = map(read, (stage1_path, stage2_path, eval_path))
        verify_arm(directory, arm, bench["selected_batch"], stage1, stage2, evaluation)
        if pair and (stage1["initialization"] != preflight["initialization"][arm]
                     or stage1["split_sha256"] != preflight["split_sha256"]
                     or not evaluation.get("wall_comparison")):
            raise ValueError(f"{arm} differs from the registered paired initialization, split or wall scoring")
        arms[arm] = evaluation["development"]
        sources[arm] = {path.relative_to(directory).as_posix(): sha256_file(path)
                        for path in (stage1_path, stage2_path, eval_path)}
    verify_equal_training(run, arm_names)
    cases = {}
    for case in DEV_CASES:
        reference = arms[arm_names[0]][case]
        reference_wall = wall_reference_signature(reference) if pair else None
        for data in arms.values():
            row = data[case]
            if any(row[k] != reference[k] for k in ("ancestor", "source_sha256", "frame_count", "fluid_cells_per_frame",
                                                     "first_shell_cells_per_frame", "h10_persistence")):
                raise ValueError(f"source, masks or persistence differ for {case}")
            if history_signature(row) != history_signature(reference) or row["long_rollout"]["target_steps"] != reference["long_rollout"]["target_steps"]:
                raise ValueError(f"physical origins or targets differ for {case}")
            if pair and row is not reference and wall_reference_signature(row) != reference_wall:
                raise ValueError(f"sidewall geometry, CFD targets or persistence differ for {case}")
        cases[case] = {}
        for metric in plan.get("primary_metrics", METRICS):
            h10 = {arm: rows[case]["h10_forecast"][metric] for arm, rows in arms.items()}
            recon = {arm: rows[case]["same_frame_reconstruction"][metric] for arm, rows in arms.items()}
            if not all(math.isfinite(v) and v >= 0 for v in (*h10.values(), *recon.values())):
                raise ValueError("invalid physical scores")
            cases[case][metric] = {"h10": h10, "reconstruction": recon, "persistence": reference["h10_persistence"][metric]}
    dominant = [arm for arm in arm_names if all(values[key][arm] == min(values[key].values())
                for metrics in cases.values() for values in metrics.values() for key in ("h10", "reconstruction"))]
    result = {"protocol_sha256": sha256_file(run/"protocol.json"), "benchmark_sha256": sha256_file(run/"benchmark.json"),
              "batch_size": bench["selected_batch"], "evidence_sha256": sources, "cases": cases,
              "dominant_arms": dominant, "blind_trajectory_used": False}
    if pair:
        from scripts.verify_matched_head_budget import verify_head_budget

        result["preflight_sha256"] = sha256_file(run/"preflight.json")
        result["verified_training_budget"] = verify_head_budget(archive_root or run.parent, run)
    write(run/"comparison.json", result)
    write_summary(run, result, arms)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-root", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--clip-weights", type=Path)
    p.add_argument("--comparison", choices=("original", "head-b"), default="original")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--verify-existing", action="store_true")
    mode.add_argument("--prepare-only", action="store_true", help="register the Head-B pair and verify initial outputs and gradients with zero updates")
    args = p.parse_args()
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (run/".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = run/"protocol.json"
        requested = protocol(args.comparison)
        if args.verify_existing:
            compare(run, args.comparison, archive_root=args.archive_root.resolve())
            return
        if args.prepare_only and args.comparison != "head-b":
            p.error("--prepare-only is for --comparison head-b")
        if not args.prepare_only and (not args.clip_weights or not args.clip_weights.is_file()):
            p.error("training requires the local CLIP weights")
        if not plan.exists():
            if args.comparison == "head-b" and any(p.name != ".run.lock" for p in run.iterdir()):
                raise ValueError("use a new directory for the registered head comparison")
            write(plan, requested)
        if read(plan) != requested:
            raise ValueError("existing run belongs to a different registered comparison")
        if args.comparison == "head-b":
            preflight = run/"preflight.json"
            if not preflight.is_file():
                call("check_matched_head_pair.py", ["--archive-root", args.archive_root.resolve(), "--output", preflight],
                     run/"preflight.log")
            verify_preflight(preflight)
            if args.prepare_only:
                print(preflight, flush=True)
                return
        train_and_evaluate(args.archive_root.resolve(), run, args.clip_weights.resolve(), args.comparison)
        compare(run, args.comparison, archive_root=args.archive_root.resolve())


if __name__ == "__main__":
    main()
