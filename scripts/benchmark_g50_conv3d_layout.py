"""Compare Conv3d weight layouts on the selected G50 training path (ABBA, isolated processes)."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import torch

from scripts.benchmark_g50_hardware import OUT, get_targets, run_trial
from flow3d.models import Flow3DStage1Autoencoder
from scripts.run_architecture_probe_pipeline import read, write
from stage1.io.checkpoint import CheckpointManager, sha256_file
from scripts.train_g50_full_stage1 import DATA, ROOT, load_frames

DEST = OUT / "conv3d_layout"
SEQUENCE = ("contiguous", "channels_last_3d", "channels_last_3d", "contiguous")


def trial(number):
    choice = read(OUT / "choice.json")
    os.sched_setaffinity(0, choice["cpu_affinity"])
    mode = choice["mode"]
    assert mode in choice["valid"]
    complete = read(ROOT / "completed.json")
    assert complete["best_sha256"] == choice["checkpoint"]
    checkpoint = Path(complete["best"])
    parent = CheckpointManager(checkpoint.parent, "dcae3d_rms_b").verify_checkpoint(checkpoint, complete["best_sha256"])
    torch.set_num_threads(16)
    data = load_frames(read(DATA / "stage1_identity.json"))["train"]
    indices = torch.randperm(len(data), generator=torch.Generator().manual_seed(4250))[:24*6].tolist()
    batches = [indices[i:i+24] for i in range(0, len(indices), 24)]
    targets = {}
    if mode in ("fast_cache", "fast_all"):
        assert (OUT / "full_targets.pt").is_file()
        full = [list(range(i, min(i+24, len(data)))) for i in range(0, len(data), 24)]
        targets = get_targets(data, full, OUT / "full_targets.pt")
    ref_file = DEST / "first_step.pt"
    reference = {} if number == 0 else torch.load(ref_file, map_location="cpu", weights_only=True, mmap=True)
    from_config = Flow3DStage1Autoencoder.from_config
    layout = SEQUENCE[number]
    counts = {}
    def create(config):
        model = from_config(config)
        if layout == "channels_last_3d":
            torch.nn.utils.convert_conv3d_weight_memory_format(model, torch.channels_last_3d)
        convs = [m for m in model.modules() if isinstance(m, torch.nn.Conv3d)]
        counts["convolutions"] = len(convs)
        counts["noncontiguous_channels_last_3d"] = sum(
            m.weight.is_contiguous(memory_format=torch.channels_last_3d) and not m.weight.is_contiguous()
            for m in convs)
        assert (counts["noncontiguous_channels_last_3d"] > 0) == (layout == "channels_last_3d")
        return model
    with patch.object(Flow3DStage1Autoencoder, "from_config", side_effect=create):
        result = run_trial(mode, data, batches, targets, parent, reference, compare=True)
    if number == 0:
        temp = ref_file.with_suffix(".partial")
        torch.save(reference, temp)
        temp.replace(ref_file)
    result.update(number=number, weight_layout=layout, mode_choice_sha256=sha256_file(OUT / "choice.json"),
                  **counts)
    write(DEST / f"trial_{number}.json", result)
    print(layout, number, result["fps"], result["check"], flush=True)


def compare():
    DEST.mkdir(parents=True, exist_ok=True)
    if (DEST / "result.json").exists():
        raise FileExistsError("A layout comparison already exists")
    rows = []
    for i, layout in enumerate(SEQUENCE):
        if (DEST / f"trial_{i}.json").exists():
            raise FileExistsError("This directory already holds a partial comparison")
        active = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                                         text=True).strip()
        if active:
            raise RuntimeError(f"GPU in use by {active}; run this comparison after other GPU jobs")
        outcome = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--trial", str(i)], check=False)
        if outcome.returncode:
            write(DEST / "result.json", dict(chosen_layout="contiguous", passed=False, failed_trial=i,
                                             failed_layout=layout, child_exit_code=outcome.returncode, trials=rows))
            return
        rows.append(read(DEST / f"trial_{i}.json"))
    assert len({r["order_sha256"] for r in rows}) == len({r["mode_choice_sha256"] for r in rows}) == 1
    control, repeat = rows[0]["check"], rows[3]["check"]
    delta_keys = ("max_weight_diff", "max_gradient_diff")
    def equivalent(check):
        return (check["parameters_checked"] == control["parameters_checked"]
                and all(check[k] <= repeat[k] for k in delta_keys)
                and all(abs(v-control["losses"][k]) <= abs(repeat["losses"][k]-control["losses"][k])
                        for k, v in check["losses"].items()))
    equal = [equivalent(r["check"]) for r in rows[1:3]]
    speedups = [rows[1]["fps"]/rows[0]["fps"], rows[2]["fps"]/rows[3]["fps"]]
    accepted = all(equal) and min(speedups) > 1
    write(DEST / "result.json", dict(mode=rows[0]["mode"], passed=accepted, within_repeat_envelope=equal,
         envelope={k:repeat[k] for k in delta_keys}, paired_throughput_ratios=speedups,
         chosen_layout="channels_last_3d" if accepted else "contiguous", trials=rows))
    print("layout accepted", accepted, "relative fps", speedups, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=int, choices=range(4))
    args = parser.parse_args()
    if args.trial is None:
        compare()
    else:
        trial(args.trial)
