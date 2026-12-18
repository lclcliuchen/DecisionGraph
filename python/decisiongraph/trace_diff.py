"""Compare local decision traces by case ID without replaying a graph."""

from __future__ import annotations

from pathlib import Path

from .experiment import _same_replay_value
from .records import Trace, read_records


def _load(path: str | Path):
    order: list[str] = []
    traces: dict[str, Trace] = {}
    for _, trace in read_records(path, Trace.from_dict):
        order.append(trace.id)
        traces[trace.id] = trace
    return order, traces


def _summary(order, traces):
    return {
        "cases": len(order),
        "steps": sum(len(traces[name].evaluation.steps) for name in order),
        "graph_sha256": sorted(
            {traces[name].graph_fingerprint for name in order}
        ),
    }


def compare_traces(baseline, candidate, *, details=False):
    """Compare trace cases, outputs and step sequences by case ID.

    ``baseline`` and ``candidate`` are JSONL trace paths. Records must already
    be valid traces; no graph is loaded or re-evaluated. Numbers compare by
    their exact binary value, matching replay verification. With ``details``,
    each changed case includes the differing output values and step counts.
    """
    if not isinstance(details, bool):
        raise TypeError("details must be a boolean")
    baseline_order, baseline_traces = _load(baseline)
    candidate_order, candidate_traces = _load(candidate)
    baseline_ids = set(baseline_order)
    candidate_ids = set(candidate_order)
    added = [name for name in candidate_order if name not in baseline_ids]
    removed = [name for name in baseline_order if name not in candidate_ids]
    changed = []
    unchanged = 0
    for name in baseline_order:
        if name not in candidate_ids:
            continue
        before = baseline_traces[name].evaluation
        after = candidate_traces[name].evaluation
        left_names = before.outputs.keys()
        right_names = after.outputs.keys()
        changed_outputs = sorted(
            output
            for output in left_names & right_names
            if not _same_replay_value(before.outputs[output], after.outputs[output])
        )
        added_outputs = sorted(right_names - left_names)
        removed_outputs = sorted(left_names - right_names)
        steps_changed = len(before.steps) != len(after.steps) or any(
            saved.node != current.node
            or not _same_replay_value(saved.value, current.value)
            for saved, current in zip(before.steps, after.steps, strict=True)
        )
        if not (changed_outputs or added_outputs or removed_outputs or steps_changed):
            unchanged += 1
            continue
        entry = {
            "case_id": name,
            "changed_outputs": changed_outputs,
            "added_outputs": added_outputs,
            "removed_outputs": removed_outputs,
            "steps_changed": steps_changed,
        }
        if details:
            names = sorted(
                set(changed_outputs) | set(added_outputs) | set(removed_outputs)
            )
            entry["outputs"] = [
                {
                    "name": output,
                    "baseline": before.outputs.get(output),
                    "candidate": after.outputs.get(output),
                }
                for output in names
            ]
            entry["step_counts"] = {
                "baseline": len(before.steps),
                "candidate": len(after.steps),
            }
        changed.append(entry)
    return {
        "baseline": _summary(baseline_order, baseline_traces),
        "candidate": _summary(candidate_order, candidate_traces),
        "added": added,
        "removed": removed,
        "changed": changed,
        "unchanged": unchanged,
    }
