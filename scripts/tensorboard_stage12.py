"""Present the two live training phases as a single TensorBoard run."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sys
import time

from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flow3d.training.tensorboard import stage_tensorboard_tag


def _published(destination):
    published = set()
    for path in sorted(destination.glob("events.out.tfevents.*")):
        for event in LegacyEventFileLoader(str(path)).Load():
            if event.HasField("summary"):
                published.update((value.tag, event.step) for value in event.summary.value)
    return published


def _convert_event(event, phase, updates_per_epoch, published):
    values_by_step = {}
    for value in event.summary.value:
        step = event.step
        if phase == "stage1" and not value.tag.startswith(("stage1/", "step/", "diagnostics/")):
            step *= updates_per_epoch
        value.tag = stage_tensorboard_tag(phase, value.tag)
        key = (value.tag, step)
        if key not in published:
            values_by_step.setdefault(step, []).append(value)
            published.add(key)
    for step, values in values_by_step.items():
        yield Event(wall_time=event.wall_time, step=step, summary=Summary(value=values))


def import_events(run_dir, destination, *, training_log=None, stage2_after=None, stage2_through=None,
                  stage2_only=False):
    if stage2_only:
        sources = {"stage2": run_dir / "tensorboard"}
        updates_per_epoch = None
    else:
        plan = json.loads((run_dir / "pipeline_plan.json").read_text())
        updates_per_epoch, remainder = divmod(plan["stage1_update_budget"], plan["stage1"]["training"]["max_epochs"])
        if remainder:
            raise ValueError("Stage 1 must have a fixed number of updates per epoch")
        sources = {phase: run_dir / phase / "tensorboard" for phase in ("stage1", "stage2")}

    continuation = stage2_after is not None
    if stage2_through is not None and (not continuation or stage2_through <= stage2_after):
        raise ValueError("Stage 2 completion step must exceed the continuation starting step")
    if continuation:
        if not destination.is_dir():
            raise FileNotFoundError(f"Combined TensorBoard output not found: {destination}")
        if training_log is not None and stage2_through is None:
            raise ValueError("Following a continuation requires its final Stage 2 step")
        published = _published(destination)
        sources = {"stage2": sources["stage2"]}
    else:
        destination.mkdir(parents=True)
        published = set()

    readers = {}
    completion_seen = False
    with closing(EventFileWriter(str(destination), flush_secs=5)) as writer:
        while True:
            received = 0
            for phase, source in sources.items():
                for path in sorted(source.glob("*/events.out.tfevents.*")):
                    if path not in readers:
                        readers[path] = LegacyEventFileLoader(str(path))
                    for event in readers[path].Load():
                        if not event.HasField("summary") or not event.summary.value:
                            continue
                        if continuation and event.step <= stage2_after:
                            continue
                        for converted in _convert_event(event, phase, updates_per_epoch, published):
                            writer.add_event(converted)
                            received += 1
            if received:
                writer.flush()
            if training_log is None:
                break
            log = training_log.read_text() if training_log.is_file() else ""
            if continuation:
                final_validation = ("stage2/validation/forecast_loss", stage2_through)
                complete = final_validation in published and "STAGE 2 CONTINUATION FINISHED" in log
            else:
                complete = "PIPELINE FINISHED" in log
            if complete and completion_seen:
                break  # Scan again after observing completion so all flushed summaries are imported.
            completion_seen = complete
            time.sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--follow-log", type=Path, help="Follow new events until the pipeline finishes")
    parser.add_argument("--stage2-only", action="store_true", help="Read Stage 2 events directly under RUN_DIR/tensorboard")
    parser.add_argument("--continue-stage2-after", type=int, help="Append only Stage 2 events after this phase-local step")
    parser.add_argument("--through-stage2-step", type=int, help="Final phase-local Stage 2 step of the continuation")
    args = parser.parse_args()
    import_events(
        args.run_dir, args.output_dir, training_log=args.follow_log,
        stage2_after=args.continue_stage2_after, stage2_through=args.through_stage2_step, stage2_only=args.stage2_only,
    )
