"""Summarize local decision traces without loading a graph."""

from __future__ import annotations

from collections import Counter

from .records import Trace, read_records
from .values import kind_of


def summarize_traces(path):
    """Return case, step and output statistics for a JSONL trace file.

    Records must be valid traces; no graph is loaded or re-evaluated. Numeric
    outputs include their minimum, maximum and mean over the recorded cases.
    Label outputs report their distinct value count.
    """
    cases = labeled = 0
    steps: list[int] = []
    fingerprints: set[str] = set()
    outputs: dict[str, dict] = {}
    for _, trace in read_records(path, Trace.from_dict):
        cases += 1
        if trace.case.expected:
            labeled += 1
        fingerprints.add(trace.graph_fingerprint)
        steps.append(len(trace.evaluation.steps))
        for name, value in trace.evaluation.outputs.items():
            entry = outputs.setdefault(
                name,
                {
                    "cases": 0,
                    "kinds": Counter(),
                    "numbers": [],
                    "labels": set(),
                },
            )
            entry["cases"] += 1
            kind = kind_of(value).value
            entry["kinds"][kind] += 1
            if kind == "number":
                entry["numbers"].append(value)
            elif kind == "label":
                entry["labels"].add(value)
    output_report = {}
    for name in sorted(outputs):
        entry = outputs[name]
        summary = {"cases": entry["cases"], "kinds": dict(entry["kinds"])}
        if entry["numbers"]:
            summary["minimum"] = min(entry["numbers"])
            summary["maximum"] = max(entry["numbers"])
            summary["mean"] = sum(entry["numbers"]) / len(entry["numbers"])
        if entry["labels"]:
            summary["distinct_labels"] = len(entry["labels"])
        output_report[name] = summary
    return {
        "cases": cases,
        "labeled_cases": labeled,
        "graph_sha256": sorted(fingerprints),
        "steps": {
            "total": sum(steps),
            "minimum": min(steps) if steps else None,
            "maximum": max(steps) if steps else None,
        },
        "outputs": output_report,
    }
