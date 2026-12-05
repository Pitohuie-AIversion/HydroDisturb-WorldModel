"""Verify G56 checkpoint pairing, shared CFD targets and predeclared H100 energy results."""
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_g56_rollout_energy import ARMS, OUT, PROTOCOL_SHA256, compare
from scripts import evaluate_g52_stage2 as g52
from stage1.io.checkpoint import sha256_file, sha256_json


def verify_checkpoints(protocol):
    training = g52.native.read(OUT.parent / "protocol.json")
    pair = g52.native.read(OUT.parent / "pair.json")
    assert training["parent_sha256"] == pair["parent_sha256_after"] == protocol["g52_sha256"]
    assert training["parent_optimizer_sha256"] == pair["optimizer_sha256_after"]
    assert pair["protocol_sha256"] == sha256_json(training)
    expected = {"g52": protocol["g52_sha256"]}
    for arm in ("control", "energy"):
        folder = OUT.parent / arm
        receipt = g52.native.read(folder / "training.json")
        checkpoint = folder / "forecaster.pt"
        for name, digest in receipt["files"].items():
            assert sha256_file(folder / name) == digest
        meta = torch.load(checkpoint, map_location="cpu", weights_only=False)["metadata"]
        assert meta["training_arm"] == arm and meta["parent_sha256"] == training["parent_sha256"]
        assert meta["energy_weight"] == training["arms"][arm]
        assert meta["protocol_sha256"] == receipt["protocol_sha256"] == pair["protocol_sha256"]
        assert meta["additional_updates"] == training["updates"] == len(receipt["rows"])
        assert meta["optimizer_updates"] == training["parent_step"] + training["updates"]
        expected[arm] = receipt["files"]["forecaster.pt"]
    assert len(set(expected.values())) == len(ARMS)
    return expected


def verify_reference(case, issue, evaluation, declared):
    source = g52.RUN / "eval" / case / f"issue{issue}.json"
    assert sha256_file(source) == evaluation["reference_sha256"] == declared["row_sha256"][f"{case}/{issue}"]
    reference = g52.native.read(source)
    crossed = g52.native.read(g52.RUN / "eval/cross_decode_h100" / case / source.name)
    archive = reference["rollout_evidence"]
    assert crossed["formal_row_sha256"] == evaluation["reference_sha256"] and crossed["rollout_evidence"] == archive
    assert reference["seeds"] == crossed["seeds"] == list(range(9100,9116))
    assert archive["native_steps_by_member"] == [100]*16
    assert len(set(archive["h100_z_sha256"])) == len(archive["h100_b_by_member"]) == 16
    assert all(len(b) == 6 for b in archive["h100_b_by_member"])


def verify():
    protocol = g52.native.read(OUT / "protocol.json")
    summary = g52.native.read(OUT / "summary.json")
    assert summary["protocol_sha256"] == sha256_file(OUT / "protocol.json") == PROTOCOL_SHA256
    assert not summary["blind_used"] and not protocol["blind_used"]
    expected = verify_checkpoints(protocol)
    declared = g52.native.read(g52.RUN / "eval/verification.json")
    groups = ("mean_members", "mean_field")
    primary = {arm: {group: [] for group in groups} for arm in ARMS}
    seen = []
    for case, origins in protocol["origins"].items():
        for issue in origins:
            rows = {arm:g52.native.read(OUT / arm / case / f"issue{issue}.json") for arm in ARMS}
            reference = rows["g52"]
            verify_reference(case, issue, reference, declared)
            seen.append(f"{case}/{issue}")
            for arm, row in rows.items():
                identity = row["identity"]
                assert expected[arm] == identity["checkpoint_sha256"] == sha256_file(Path(identity["checkpoint"]))
                assert identity["codec_sha256"] == protocol["frozen_g51_sha256"] and identity["clip_sha256"] == protocol["clip_sha256"]
                assert identity["arm"] == arm and identity["protocol_sha256"] == PROTOCOL_SHA256
                assert row["history_sha256"] == reference["history_sha256"] and row["source"] == reference["source"]
                assert list(map(int, row["leads"])) == protocol["native_leads"]
                for h, score in row["leads"].items():
                    peer = reference["leads"][h]
                    assert score["target_sha256"] == peer["target_sha256"]
                    compare({k:score[k] for k in ("truth","hold","hold_metrics")}, peer)
                    if h == "100":
                        for group in groups:
                            ratio = score[group]["fluctuation_m2_s2"] / score["truth"]["fluctuation_m2_s2"]
                            primary[arm][group].append(float(abs(np.log(ratio))))
    for arm in ARMS:
        for group, values in primary[arm].items():
            np.testing.assert_allclose(np.mean(values), summary["h100_primary"][arm][group], rtol=1e-14)
    improvement_counts = {key:int(np.sum(np.array(primary["energy"][key]) < primary["control"][key])) for key in groups}
    g52.native.save(OUT / "paired_verification.json", dict(
        verified=True, blind_used=False, checkpoint_sha256=expected, distinct_development_trajectories=len(protocol["origins"]),
        matched_origins=seen, members_per_origin=len(protocol["ensemble_seeds"]), native_leads=protocol["native_leads"],
        h100_archived_member_latent_hashes_and_six_component_stats_checked=len(seen)*len(protocol["ensemble_seeds"]),
        energy_vs_control_lower_absolute_log_errors_at_h100=improvement_counts,
        paired_h100_primary=summary["h100_primary"], per_origin_h100_primary=primary,
        protocol_sha256=PROTOCOL_SHA256, summary_sha256=sha256_file(OUT / "summary.json"),
        verifier_sha256=sha256_file(__file__)))
    print("Verified checkpoint pairing, shared CFD targets and H100 primary scores.",
          summary["h100_primary"], improvement_counts)


if __name__ == "__main__":
    verify()
