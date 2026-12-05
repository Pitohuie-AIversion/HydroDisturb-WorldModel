"""Run the FlowWorld3D architecture branches and bind the diagram to the resulting evidence."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree

import torch

from stage1.io.manifest import sha256_file
from stage1.io.checkpoint import CheckpointManager, sha256_json


SCRIPTS = Path(__file__).resolve().parent
DIAGRAM = SCRIPTS.parent / "docs/FlowWorld3D_V1_3_2_技术路线修订版.drawio"
EXECUTION_DIAGRAM = SCRIPTS.parent / "docs/FlowWorld3D_V1_3_5_技术路线修订版.drawio"
CASES = {"re40k_wm_50steps", "re500k_wm_50steps"}
WALL_FLUX_REPORT = "cylinder_wall/verification.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_stages(root, out, weights):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("choose an empty output directory for a new run, or use --verify-existing")
    out.mkdir(parents=True, exist_ok=True)
    stages = [
        ("probe", "run_architecture_probe_pipeline.py", ["--archive-root", root, "--output", out/"probe"]),
        ("candidates", "check_candidate_flow_pipeline.py", ["--archive-root", root, "--output", out/"candidates",
                                                            "--clip-weights", weights]),
        ("cylinder_wall", "check_cylinder_wall_flux.py",
         ["--archive-root", root, "--candidates", out/"candidates", "--output", out/WALL_FLUX_REPORT]),
        ("rollout", "check_flow3d_rollout_paths.py", ["--archive-root", root, "--output", out/"rollout/verification.json"]),
        ("readout", "evaluate_g13_si_blend.py", ["--g13-dir", root/"g13_forecast_lock", "--output", out/"readout/validation.json"]),
        ("wall", "compare_stage2_wall_gradient.py", ["--archive-root", root, "--output", out/"wall"]),
        ("ctu", "check_flow3d_common_ctu.py", ["--archive-root", root, "--output", out/"ctu/verification.json"]),
        ("auxiliary", "check_flow3d_auxiliary_physics.py",
         ["--archive-root", root, "--output", out/"auxiliary/verification.json"]),
        ("candidate_development", "check_candidate_development.py",
         ["--archive-root", root, "--candidates", out/"candidates", "--clip-weights", weights,
          "--output", out/"candidate_development"]),
    ]
    for name, script, args in stages:
        print(f"Running {name}", flush=True)
        with (out/f"{name}.log").open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, str(SCRIPTS/script), *map(str, args)], check=True, stdout=log,
                           stderr=subprocess.STDOUT)


def diagram_edges(candidate_development=False, wall_flux=False):
    # One entry per drawn arrow. Multiple arrows can belong to the same measured execution.
    entries = {}

    def register(ids, route, evidence):
        for edge in ids:
            if edge in entries:
                raise ValueError(f"duplicate diagram edge {edge}")
            entries[edge] = dict(route=route, evidence=evidence)

    register([f"g9-e{i:02d}" for i in (*range(1,19), 21, 22)], "deterministic",
             ["probe/forecast_evidence.json", "rollout/verification.json"])
    register(["g9-e19", "g9-e20", "g13-mix-score", "g13-raw-history"], "si_readout", ["readout/validation.json"])

    def fm(ids, route, evidence):
        register([f"e_{i:03d}" for i in ids], route, evidence)

    fm([0,1,2,3,10,11,12,13,14,15,16,19,20,21,24,67,68,69,70], "cfd_codec_and_losses",
       ["probe/stage1_evidence.json", "candidates/verification.json", "auxiliary/verification.json"])
    fm([17,18,22,23], "extended_curl_readout_and_partial_wall_diagnostics", ["candidates/verification.json"])
    gate = ["candidate_development/verification.json"] if candidate_development else []
    fm([25,26,77], "candidate_frozen_development" if gate else "pending_candidate_development", gate)
    fm([27], "candidate_cache_export_for_evaluation", ["candidates/verification.json", *gate])
    fm([28,29,30,31,32,33,54,59,75], "frozen_cache_and_development_split",
       ["probe/stage2_evidence.json", "candidates/verification.json"])
    fm([5,7,9,34,36,39,41,44,45,46,47,48,49,50,51,52,53,55,56,58,60,61,
        71,72,73,74,80], "conditioned_flow_matching", ["candidates/verification.json"])
    fm([38,43], "causal_endpoint_regime_summary", ["candidates/verification.json"])
    fm([4,6,35,40], "cfd_conditions_with_missing_boundary_id", ["candidates/verification.json"])
    fm([62,63,64], "development_readout_diagnostics", ["candidates/verification.json", *gate])
    fm([65,66], "development_text_sensitivity_and_sampling_cost", ["candidates/verification.json"])
    fm([76], "reserved_final_test", [])
    fm([8,37,42], "known_action_interface_fixture", ["candidates/verification.json"])
    fm([57], "fast_latent_and_full_si_outputs", ["candidates/verification.json"])
    fm([78,79], "requires_real_paired_interventions", ["candidates/verification.json"])
    register([f"ve_{n:02d}" for n in (0,1,2,3,4,5)], "g13_offline_paired_diagnostics",
             ["rollout/verification.json"])
    register(["ve_06", "ve_07"], "feedback_gradient_check_and_h2_h4_training", ["rollout/verification.json"])
    register(["ve_08","ve_09"], "costs_measured_at_different_horizons", ["rollout/verification.json", "candidates/verification.json"])
    register(["ve_10"], "g13_paired_text_update_and_candidate_inference_ablation",
             ["rollout/verification.json", "candidates/verification.json"])
    register(["ve_11"], "requires_real_paired_interventions", ["candidates/verification.json"])
    register(["g13-wall-score"], "paired_near_wall_supervision", ["wall/training.json", "wall/validation.json"])
    register(["g15-e-" + s for s in ("cf-n","cf-e","n-l","e-p","l-l","p-l","back")], "joint_probe_supervision",
             ["probe/stage1_evidence.json"])
    register(["g15-e-" + s for s in ("handoff","ex-c","c-t","s-f")], "new_codec_to_dynamics",
             ["probe/stage1_evidence.json", "probe/stage2_evidence.json"])
    register(["g15-e-f-q", "g15-e-f-u"], "fast_latent_and_full_si_outputs", ["probe/forecast_evidence.json"])
    register(["g15-e-old-fit", "g15-e-fit-dev"], "frozen_representation_checks", ["probe/frozen_probe.json"])
    register(["g15-e-cc-fm", "g15-e-fm-sample", "g15-e-sample-curl"], "conditioned_flow_matching",
             ["candidates/verification.json"])
    register(["g15-e-action-cond","g15-e-cond-fm"], "known_action_interface_fixture", ["candidates/verification.json"])
    result = {}
    for diagram in (DIAGRAM, EXECUTION_DIAGRAM):
        seen = set()
        for page in ElementTree.parse(diagram).iter("diagram"):
            for cell in page.iter("mxCell"):
                if cell.get("edge") != "1":
                    continue
                edge, source, target = (cell.attrib[key] for key in ("id", "source", "target"))
                if edge in seen:
                    raise ValueError(f"duplicate edge {edge} in {diagram.name}")
                seen.add(edge)
                if edge in result:
                    original = result[edge]
                    if (source, target) != (original["source"], original["target"]):
                        raise ValueError(f"execution diagram changed the endpoints of original edge {edge}")
                    original["execution_page"] = page.get("name")
                else:
                    result[edge] = dict(id=edge, diagram=diagram.name, page=page.get("name"), source=source,
                                        target=target, **entries.pop(edge))
    if any(row["diagram"] == DIAGRAM.name and "execution_page" not in row for row in result.values()):
        raise ValueError("execution diagram omitted an edge from the confirmed architecture")
    if entries:
        raise ValueError(f"unmatched architecture arrows: {list(entries)}")
    if wall_flux:
        for edge in result.values():
            if edge["id"] in {"e_018", "e_019", "e_022", "e_023"}:
                edge["evidence"] = [*edge["evidence"], WALL_FLUX_REPORT]
                if edge["id"] != "e_019":
                    edge["route"] = "extended_curl_readout_with_estimated_wall_flux"
    return list(result.values())


def check_candidate_development(out, report, candidate):
    manifest_path = out/"candidates/cache_manifest.json"
    hashes = report["hashes"]
    expected = {
        "codec_sha256": read(manifest_path)["checkpoint_sha256"],
        "cache_manifest_sha256": sha256_file(manifest_path),
        "forecaster_sha256": candidate["hashes"]["forecaster.pt"],
        "candidate_verification_sha256": sha256_file(out/"candidates/verification.json"),
        "independent_probe_sha256": sha256_file(out/"candidate_development/independent_probe.pt"),
    }
    if any(hashes[key] != digest for key, digest in expected.items()):
        raise ValueError("development evidence belongs to a different candidate run")
    cases = report["development"]
    ancestors = {row["ancestor"] for row in cases.values()}
    if (set(cases) != CASES or len(ancestors) != len(CASES) or not report["train_ancestors"]
            or ancestors.intersection(report["train_ancestors"]) or report["blind_trajectory_used"] is not False):
        raise ValueError("candidate development cases violate the train/development split")
    for case, row in cases.items():
        if (row["origin_count"] != len(row["origins"]) or row["origin_count"] < 1 or not row["frozen_probe"]
                or row["frame_count"] < 14):
            raise ValueError(f"missing four-frame history, H10 forecast or frozen probe for {case}")
        for origin in row["origins"]:
            if len(origin["history_steps"]) != 4 or [r["lead"] for r in origin["leads"]] != list(range(1, 11)):
                raise ValueError(f"incomplete four-frame H10 evidence for {case}")
        rollout = row["long_rollout"]
        if (rollout["history_steps"] != row["origins"][0]["history_steps"] or rollout["horizon"] != 45
                or len(rollout["target_steps"]) != 45 or set(rollout["lead_scores"]) != {"10", "20", "45"}):
            raise ValueError(f"candidate did not complete the original diagram's transient horizons for {case}")
        for lead, score in rollout["lead_scores"].items():
            if score["target_step"] != rollout["target_steps"][int(lead) - 1] or score["lead"] != int(lead):
                raise ValueError(f"misaligned development score at lead {lead} for {case}")
            for prediction in ("forecast", "persistence"):
                if any(not math.isfinite(score[prediction][k]) or score[prediction][k] < 0 for k in
                       ("velocity_vector_rmse_m_s", "pressure_rmse_pa", "first_shell_velocity_vector_rmse_m_s")):
                    raise ValueError(f"invalid SI development forecast or near-wall score for {case}")
        for result in ("same_frame_reconstruction", "h10_forecast", "h10_persistence"):
            for unit in ("velocity_vector_rmse_m_s", "pressure_rmse_pa"):
                value = row[result][unit]
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"invalid {result} {unit} for {case}")


def check_candidate_training(directory, candidate, *, previous_candidate=None):
    """Reconcile the candidate report with the saved trainer state and the frozen weights it produced."""
    report = candidate["codec"]
    protocol = report["training_protocol"]
    manager = CheckpointManager(directory)
    digest = protocol["trained_checkpoint_sha256"]
    saved = manager.verify_checkpoint(directory/protocol["trained_checkpoint"], digest)
    manifest = read(directory/"cache_manifest.json")
    frozen = manager.verify_checkpoint(directory/manifest["checkpoint"], manifest["checkpoint_sha256"])
    if (saved["checkpoint_kind"] != "resume" or frozen["checkpoint_kind"] != "weights"
            or frozen["contract"]["original_checkpoint_sha256"] != digest
            or frozen["config_sha256"] != saved["config_sha256"]
            or saved["config_sha256"] != sha256_json(saved["config"])
            or saved["contract"]["weight_source"] != "raw" or saved["ema_state_dict"] is not None
            or saved["scheduler_state_dict"] is not None or saved["scaler_state_dict"] is not None
            or (saved["epoch"], saved["global_step"]) != (frozen["epoch"], frozen["global_step"])):
        raise ValueError("candidate resume checkpoint and exported weights do not belong to the same update")
    config = saved["config"]
    training = config["training"]
    source = candidate["sources"]["train"]
    filename = Path(source["source"]).name
    identity = {"files": {filename: source["sha256"]},
                "splits": {"train": [[filename, source["case"], source["steps"][0]]], "val": [], "test": []}}
    if (config["candidate_training"]["split_identity"] != identity or protocol["split_identity"] != identity
            or training["split_sha256"] != sha256_json(identity) or saved["contract"]["split_sha256"] != sha256_json(identity)
            or config["candidate_training"]["parent_checkpoint_sha256"] != report["parent_sha256"]):
        raise ValueError("candidate update and checkpoint disagree on training data or parent weights")
    for key in ("amp", "amp_dtype", "batch_size", "learning_rate", "betas", "weight_decay", "ema", "scheduler", "optimizer"):
        if training[key] != protocol[key]:
            raise ValueError(f"candidate training report differs from checkpoint configuration for {key}")
    for key in ("cpu_threads", "num_workers", "deterministic_algorithms", "cublas_workspace_config"):
        if config["runtime"][key] != protocol[key]:
            raise ValueError(f"candidate runtime differs from recorded protocol for {key}")
    group, = saved["optimizer_state_dict"]["param_groups"]
    if (group["lr"] != training["learning_rate"] or list(group["betas"]) != training["betas"]
            or group["weight_decay"] != training["weight_decay"]
            or saved["metrics"] != report["train_metrics"]):
        raise ValueError("candidate AdamW state or loss record disagrees with the training protocol")
    metrics = saved["metrics"]
    # The diagnostic averages four channels; the trainer logs the sum of three velocity
    # components per fluid cell and pressure separately, before applying their weights.
    if not math.isclose(metrics["train_loss_vel"] + metrics["train_loss_press"],
                        4 * report["diagnostic_channel_mean_mse"], rel_tol=1e-5, abs_tol=1e-8):
        raise ValueError("candidate did not use the official per-fluid-cell reconstruction reduction")
    objective = (config["loss"]["reconstruction_weight"] * metrics["train_loss_vel"]
                 + config["loss"]["pressure_weight"] * metrics["train_loss_press"] + metrics["train_loss_aux"])
    if not math.isclose(metrics["train_loss"], objective, rel_tol=1e-5, abs_tol=1e-8):
        raise ValueError("the saved training loss does not match the weighted Stage 1 objective")
    resume = report["resume_verification"]
    if (resume["checkpoint_sha256"] != digest or resume["restored_global_step"] != saved["global_step"]
            or resume["restored_epoch"] != saved["epoch"] or resume["continued_epoch"] != saved["epoch"] + 1
            or resume["continued_global_step"] != saved["global_step"] + 1 or resume["changed_model_tensors"] <= 0
            or not all(resume[key] is True for key in ("model_state_exact", "optimizer_state_exact",
                                                        "rng_state_exact", "loader_state_exact", "metrics_exact"))):
        raise ValueError("resumed candidate did not reproduce the next uninterrupted update")
    if previous_candidate is not None:
        from scripts.verify_candidate_resume import model_state_sha256

        expected = previous_candidate["codec"]["resume_verification"]
        actual = model_state_sha256(saved["model_state_dict"])
        if (protocol["resumed_from_sha256"] != expected["checkpoint_sha256"]
                or config["candidate_training"]["resumed_from_sha256"] != expected["checkpoint_sha256"]
                or (saved["epoch"], saved["global_step"]) != (expected["continued_epoch"], expected["continued_global_step"])
                or metrics["train_loss"] != expected["continued_loss"] or actual != expected["continued_model_state_sha256"]):
            raise ValueError("external --resume-codec run differs from uninterrupted continuation")
        return {"previous_checkpoint_sha256": expected["checkpoint_sha256"], "checkpoint_sha256": digest,
                "global_step": saved["global_step"], "loss": metrics["train_loss"], "model_state_sha256": actual}


def _compare_wall_values(saved, recomputed, context, *, rel_tol=1e-9, abs_tol=1e-12):
    if saved.keys() != recomputed.keys():
        raise ValueError(f"incomplete wall-flux replay for {context}")
    for key, value in recomputed.items():
        observed = saved[key]
        if isinstance(value, float):
            matches = type(observed) in (int, float) and math.isclose(observed, value, rel_tol=rel_tol, abs_tol=abs_tol)
        else:
            matches = observed == value
        if not matches:
            raise ValueError(f"wall-flux replay differs for {context}.{key}")


def verify_wall_replay(record, replay):
    """Reconcile frozen inputs, target clocks, forecast, persistence and same-frame readout."""
    measurements = ("frames", "same_frame_reconstruction")
    if ({k: v for k, v in record.items() if k not in measurements} !=
            {k: v for k, v in replay.items() if k not in measurements}):
        raise ValueError("wall-flux report has different input or method provenance")
    for saved, recomputed in zip(record["frames"], replay["frames"], strict=True):
        comparisons = ("flux", "persistence_flux")
        if ({k: v for k, v in saved.items() if k not in comparisons} !=
                {k: v for k, v in recomputed.items() if k not in comparisons}):
            raise ValueError("wall-flux report has different solver steps or target clocks")
        for name in comparisons:
            actual, expected = saved[name], recomputed[name]
            if expected["status"] != "estimated":
                raise ValueError("incomplete paired cylinder-wall flux measurement")
            _compare_wall_values(actual, expected, f"lead {saved['lead']} {name}")
    saved = record.get("same_frame_reconstruction", {})
    expected = replay["same_frame_reconstruction"]
    if saved.keys() != expected.keys() or expected["flux"]["status"] != "estimated":
        raise ValueError("missing paired same-frame Stage 1 reconstruction")
    # This field is decoded afresh in FP32. It can differ slightly with the CPU kernels in use.
    metadata = ("target_step", "target_time_s", "target_time_ctu")
    if any(saved[key] != expected[key] for key in metadata):
        raise ValueError("wall-flux reconstruction target differs from CFD")
    scores = {k: value for k, value in expected.items() if k not in (*metadata, "flux")}
    _compare_wall_values({k: saved[k] for k in scores}, scores, "same-frame G1", rel_tol=1e-5, abs_tol=1e-8)
    _compare_wall_values(saved["flux"], expected["flux"], "same-frame G1 flux", rel_tol=1e-5, abs_tol=1e-8)


def audit(root, out, *, fresh=False):
    development_path = out/"candidate_development/verification.json"
    if fresh and not development_path.is_file():
        raise ValueError("fresh runs require development forecasts from the matching candidate codec and FM")
    has_wall_flux = (out/WALL_FLUX_REPORT).is_file()
    if fresh and not has_wall_flux:
        raise ValueError("missing paired cylinder-wall flux evidence")
    edges = diagram_edges(development_path.is_file(), wall_flux=has_wall_flux)
    paths = {path for e in edges for path in e["evidence"]} | {"ctu/verification.json"}
    records = {p: read(out/p) for p in paths}
    training, dynamics = records["probe/stage1_evidence.json"], records["probe/stage2_evidence.json"]
    manifest = out/"probe/cache/cache_manifest.json"
    codec_info = read(manifest)
    codec_file = manifest.parent/codec_info["checkpoint"]
    if sha256_file(codec_file) != dynamics["codec_sha256"] or sha256_file(manifest) != dynamics["cache_manifest_sha256"]:
        raise ValueError("trained dynamics do not match the exported Stage 1 codec and cache")
    codec = torch.load(codec_file, map_location="cpu", weights_only=True)
    if codec["contract"]["original_checkpoint_sha256"] != training["new_checkpoint_sha256"]:
        raise ValueError("frozen codec is not derived from this Stage 1 training run")
    if sha256_file(out/"probe/stage2/forecaster.pt") != dynamics["forecaster_sha256"]:
        raise ValueError("trained Mode-Res weights changed")
    if not all(g["encoder_stem_grad_norm"] > 0 and g["probe_head_grad_norm"] > 0
               for g in training["gradients_from_each_supervised_loss"].values()):
        raise ValueError("probe supervision did not reach both encoder and probe")
    forecasts = records["probe/forecast_evidence.json"]
    if set(forecasts) != CASES or not all(row["latent_only_matches_full_values"] for row in forecasts.values()):
        raise ValueError("missing development history replay or inconsistent fast readout")
    for case, report in forecasts.items():
        for suffix, key in (("", "forecast_sha256"), ("_latent_only", "latent_only_sha256")):
            if sha256_file(out/"probe/forecast"/f"{case}{suffix}.npz") != report[key]:
                raise ValueError("raw-history forecast has changed")
    candidate = records["candidates/verification.json"]
    if has_wall_flux:
        from scripts.check_cylinder_wall_flux import evaluate_archive

        verify_wall_replay(records[WALL_FLUX_REPORT], evaluate_archive(root, out/"candidates"))
    official_training = candidate.get("format") == "flow3d.candidate.official-stage1.v2"
    continuation = None
    if fresh and not official_training:
        raise ValueError("new runs require a candidate trained with the official Stage 1 objective")
    if official_training:
        check_candidate_training(out/"candidates", candidate)
        completed_resume = out/"resumed/verification.json"
        if completed_resume.is_file():
            continuation = check_candidate_training(completed_resume.parent, read(completed_resume),
                                                     previous_candidate=candidate)
            paths.add("resumed/verification.json")
    if official_training or candidate.get("format") == "flow3d.candidate.structured_actions.v1":
        if not development_path.is_file():
            raise ValueError("missing the frozen Head-B candidate's development report")
        check_candidate_development(out, records["candidate_development/verification.json"], candidate)
        grad = candidate["codec"]["gradients_from_each_supervised_loss"]
        if set(grad) != {"enstrophy", "spectrum"} or any(
                not math.isfinite(g[k]) or g[k] <= 0 for g in grad.values()
                for k in ("encoder_stem_grad_norm", "probe_head_grad_norm")):
            raise ValueError("candidate probe losses must reach the Head-B encoder and both probe heads")
        controls = candidate["fm_eval"]["paired_action_interface"]["synthetic_plan_feature_sensitivity"]
        if (candidate["fm_eval"]["condition_token_shape"] != [1, 5, 256]
                or set(controls) != {"action_direction_xyz", "action_frequency_hz"}
                or any(not math.isfinite(row["velocity_vector_rms_m_s"]) or row["velocity_vector_rms_m_s"] <= 0
                       for row in controls.values())):
            raise ValueError("missing structured action or condition token evidence")
    restored = candidate["cache_roundtrip"]
    if not restored["verified_all_values"] or not restored["fm_training_and_dev_use_restored_inputs"]:
        raise ValueError("candidate did not consume the reloaded short-window cache")
    if not candidate["raw_cli_exact_match"] or not all(row["fast_matches_full"] for row in candidate["fast_cli"].values()):
        raise ValueError("FM full/fast readout replay failed")
    if set(candidate["fm_eval"]["nfe"]) != {"1", "2", "4"} or set(candidate["fast_cli"]) != {"raw_cli", "ensemble"}:
        raise ValueError("FM integration or member-layout comparison is incomplete")
    for nfe, record in candidate["fm_eval"]["nfe"].items():
        scores = record["si_ensemble_scores_by_lead"]
        if (len(scores) != 2 or record["velocity_calls"] != 4 * int(nfe)
                or any(s["ensemble_size"] != 2 or not all(math.isfinite(s[k]) for k in
                       ("velocity_energy_score_m_s", "pressure_crps_pa")) for s in scores)):
            raise ValueError("FM integration counts or SI ensemble scoring are inconsistent")
    actions = candidate["fm_eval"]["paired_action_interface"]
    if not actions["late_publication_exactly_masked"] or actions["cf_truth_direction_accuracy"] is not None:
        raise ValueError("unexpected future action visibility or ungrounded physical direction score")
    for name, digest in candidate["hashes"].items():
        if sha256_file(out/"candidates"/name) != digest:
            raise ValueError(f"candidate artifact changed: {name}")
    if set(records["rollout/verification.json"]["development"]) != CASES or set(records["ctu/verification.json"]["cases"]) != CASES:
        raise ValueError("missing paired development comparison")
    pairs = read(root/"g3_fullflow_v1/data_availability.json")["available_intervention_pairs"]
    if pairs != 0:
        raise ValueError("paired intervention inventory changed; re-evaluate the action branch")
    if set(records["wall/validation.json"]["summary"]) != CASES or set(records["readout/validation.json"]["summary"]) != CASES:
        raise ValueError("wall or SI readout evaluation is missing a development ancestor")
    frozen = records["probe/frozen_probe.json"]
    if not frozen["frozen_codec_verified"] or set(frozen["development"]) != CASES:
        raise ValueError("missing independent frozen probe check")
    ledger = dict(diagram=DIAGRAM.name, diagram_sha256=sha256_file(DIAGRAM), edges=edges,
                  execution_diagram=EXECUTION_DIAGRAM.name, execution_diagram_sha256=sha256_file(EXECUTION_DIAGRAM),
                  counts_by_diagram=dict(Counter(e["diagram"] for e in edges)),
                  counts_by_route=dict(Counter(e["route"] for e in edges)),
                  evidence_sha256={s: sha256_file(out/s) for s in sorted(paths)},
                  available_real_cfd_action_pairs=pairs, blind_trajectory_used=False,
                  extra_checks={"common_convective_time": "ctu/verification.json", "frozen_a854_probe": "probe/frozen_probe.json"},
                  qualifications={
                      "boundary_conditions": "source density and geometry ID are available; the missing BC ID is masked, and a labelled fixture tests sensitivity",
                      "model_selection": "the candidate was trained for one codec and two FM updates; development measurements alone do not authorize model selection",
                      "candidate_cache_export_for_evaluation": "the candidate snapshot is frozen to evaluate it; no decision to promote this model has been made",
                      "candidate_frozen_development": "candidate-specific probe, reconstruction and H10 development measurements; equal-budget architecture selection is still pending",
                      "reserved_final_test": "the user reserved Re=100000 for a later model; this edge has no evaluation result",
                      "development_text_sensitivity_and_sampling_cost": "common-noise prompt and NFE comparisons are development measurements; physical action labels are unavailable",
                      "costs_measured_at_different_horizons": "development timings cover different horizons and decode workloads",
                      "original_score_horizons": "each development trajectory has 50 frames including four at issue; H50/H100 and steady-state phase remain unassessed",
                      "causal_endpoint_regime_summary": "for the fourth frame's regime slot only the first and last summaries enter the endpoint difference; the Clean track consumes every frame",
                      "extended_curl_readout_and_partial_wall_diagnostics": (
                          "The candidate includes grad(phi) and mean flow in addition to curl(A). Its curl identity is tested on curl(A). "
                          + ("The paired sidewall estimate is included in the readout evidence." if has_wall_flux else
                             "Near-wall normal speed and outer ROI flux are available. Cylinder-surface flux was not estimated.")),
                      "feedback_gradient_check_and_h2_h4_training": "the G13 arms optimize all H2 or H4 targets. The specified one-step versus detached two-step training comparison is pending",
                      "g13_paired_text_update_and_candidate_inference_ablation": "the one-update train comparison belongs to G13; the FM text toggle is an inference diagnostic",
                      "candidate_training_protocol": ("the candidate uses the official Stage 1 trainer and its actual training configuration; restoration reproduces the next controlled update"
                                                      if official_training else
                                                      "this historical candidate used channel-mean reconstruction and its own optimizer; the saved parent training configuration differs from the update"),
                      "observation_histories": "four measured frames at issue; teacher-forced refresh and crossed future z/b are offline diagnostics",
                  },
                  scope="routing and gradient checks on train/development CFD; synthetic action schedules verify the interface only")
    if continuation is not None:
        ledger["external_candidate_continuation"] = continuation
    if has_wall_flux:
        ledger["extra_checks"]["cylinder_wall_flux"] = WALL_FLUX_REPORT
        ledger["qualifications"]["extended_curl_readout_with_estimated_wall_flux"] = (
            "Paired sidewall flux estimates use the same-frame G1 reconstruction, the two forecast leads and "
            "time-aligned CFD cell-centre velocities. The circular lateral surface spans the sampled Z slabs. "
            "Solver wall-face velocities were not exported."
        )
    destination = out/"dataflow.json"
    temp = destination.with_suffix(".json.tmp")
    temp.write_text(json.dumps(ledger, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(destination)
    lines = [
        "# FlowWorld3D 架构数据流实测", "",
        f"V1.3.2 原图共 {ledger['counts_by_diagram'][DIAGRAM.name]} 条连线，V1.3.5 另有 {ledger['counts_by_diagram'][EXECUTION_DIAGRAM.name]} 条。原图各连线在后续图中的起点、终点均已核对。",
        "建模与评分使用训练和开发轨迹，Re=10 万继续封存。", "",
        "| 数据路径 | 本次执行 | 记录 |", "|---|---|---|",
        f"| Head-A 的 CFD 标签 → 潜空间 probe → 编码器 | {training['train_frames']} 个训练帧，{len(training['steps'])} 次更新，拟能、能谱分别检查梯度 | [Stage 1](probe/stage1_evidence.json) |",
        "| Head-A → 配套缓存 → Mode-Res → 预测 z、b | 重新编码并训练配套时序模型，在两个独立开发工况各从四帧预测十步 | [Stage 2](probe/stage2_evidence.json) · [预测](probe/forecast_evidence.json) |",
        "| 冻结 A854 → 独立物理探针 | 仅用训练祖先拟合，逐开发工况与训练均值比较 | [独立探针](probe/frozen_probe.json) |",
        "| RMSNorm、Curl、CLIP、条件 FM | 用真实开发历史滚动两步，比较 1/2/4 次积分调用和单成员／双成员；同步核对快速与完整读出 | [候选验收](candidates/verification.json) |",
        ("| 冻结 Head-B → 同帧重构、独立 probe 和条件 FM 自由预测 | 两条公开开发祖先分别评估 H10/H20/H45 的速度、压力和近壁误差，与末帧持久性预报比较。H50/H100 与稳态相位待验 | [候选开发评分](candidate_development/verification.json) |"
         if development_path.is_file() else "| 冻结 Head-B 开发验证 | 本次运行缺少该模型的独立 probe、双工况重构与十步评估记录 | 待验 |"),
        "| Stage 1 可选物理约束 | 流体内涡量、统计量一致性监督及 Head-A 有限步投影 | [物理约束](auxiliary/verification.json) |",
        "| 诊断和物理场读出 | 交叉解码、刷新历史、反馈梯度、文本消融、原始两帧混合、近壁配对监督 | [滚动诊断](rollout/verification.json) · [混合](readout/validation.json) · [近壁](wall/validation.json) |",
        "| 无量纲时距对齐 | 两个开发工况均给出 0.27 CTU 历史，向前预测 0.90 CTU。对存档 SI 场做时间插值 | [原生帧索引与权重](ctu/verification.json) |",
        "| 成对动作响应 | 同一真实历史和噪声下改变人工计划，检查动作接口与评分公式。真实成对 CFD 为 0，物理响应幅值与方向待验 | [动作记录](candidates/verification.json) |",
        "", "候选路径使用 CFD 的真实密度和几何标识。原始边界条件标识缺失，真实运行保留缺失掩码，另用人工标识验证接口。每个开发 Re 只有一条独立轨迹，本次结果用于确认数据流与监督。",
        "", "候选 Head-B 额外启用标量势梯度及均值分量。流态条件槽使用窗口末帧和首末差，Clean 通路读取全部四帧。",
        ("已从流体侧格心速度估算圆柱侧壁净通量、绝对通量和局部法向速度误差。"
         "两步预测和末帧保持预报分别与同时刻 CFD 配对，最后一个目标步还验证了 Stage 1 使用同帧潜变量和统计量的重构。"
         "[逐项结果](cylinder_wall/verification.json)" if has_wall_flux else
         "本次历史验收保留了近壁法向速度和 ROI 外表面通量，缺少圆柱侧壁积分结果。"),
        "", ("本次候选使用正式 Stage 1 训练器计算重构、物理约束和 probe 损失。已核对实际训练配置、AdamW 状态及冻结来源，并逐项比较从训练检查点恢复后的下一步更新。"
             if official_training else "本次历史候选按四个通道取均值计算重构，其检查点保留的父配置与实际更新参数有差异。"),
        "", "第二页的一步训练与截断回填两步训练配对、候选 CLIP 同预算空文本训练、五种方法统一起点与解码成本的对比仍待完成。",
        "", "[逐条连线与证据哈希](dataflow.json)", "",
    ]
    if development_path.is_file():
        lines.extend(["## 冻结 Head-B 与配套条件 FM 的开发误差", "",
                      "下表为全场速度向量 RMSE，单位 m/s。H10 合并同一轨迹的三个起点，H45 使用第一个起点。每个起点只提供四帧真实观测。", "",
                      "| 开发轨迹 | H10 条件 FM | H10 末帧保持 | H45 条件 FM | H45 末帧保持 |",
                      "|---|---:|---:|---:|---:|"])
        for name, row in records["candidate_development/verification.json"]["development"].items():
            h45 = row["long_rollout"]["lead_scores"]["45"]
            unit = "velocity_vector_rmse_m_s"
            lines.append(f"| {name} | {row['h10_forecast'][unit]:.4f} | {row['h10_persistence'][unit]:.4f} "
                         f"| {h45['forecast'][unit]:.4f} | {h45['persistence'][unit]:.4f} |")
        lines.extend(["", "此候选只更新了一步编解码器、两步条件 FM。两工况的压力、近壁速度、每个预测起点和独立 probe 的各能谱分箱见[逐项评分](candidate_development/verification.json)。", ""])
    if continuation is not None:
        lines.extend(["独立进程通过 `--resume-codec` 从上述候选训练检查点继续一轮。"
                      f"第 {continuation['global_step']} 步的总损失为 {continuation['loss']:.8f}，"
                      "损失与模型全部状态张量的内容哈希均与不中断对照完全一致。[续训记录](resumed/verification.json)", ""])
    (out/"summary.md").write_text("\n".join(lines), encoding="utf-8")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--clip-weights", type=Path, help="official frozen OpenAI CLIP ViT-B/32 weights")
    parser.add_argument("--verify-existing", action="store_true", help="reconcile the evidence from completed stages")
    args = parser.parse_args()
    out, root = args.output.resolve(), args.archive_root.resolve()
    if not args.verify_existing:
        if not args.clip_weights or not args.clip_weights.is_file():
            parser.error("new runs require --clip-weights")
        run_stages(root, out, args.clip_weights.resolve())
    print(audit(root, out, fresh=not args.verify_existing))
