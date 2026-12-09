"""Select a local neural actor using a validation dataset and a third split."""

import argparse
import json
from pathlib import Path

import torch
from neural_imitation import service_data

from decisiongraph import PolicyEnvironment
from decisiongraph.neural import (
    ImitationDataset,
    ImitationSelectionCheckpoint,
    ImitationSelectionSettings,
    ValidatedImitationTrainer,
)


def third_service_data():
    """Declare three independent service states and teacher probabilities."""
    rows = (("quiet", -2.2, 0.045), ("steady", 0.55, 0.72), ("full", 3.25, 0.985))
    raw = {
        "schema": "decisiongraph.policy-environment.v2",
        "initial": "steady",
        "horizon": 1,
        "discount": 1,
        "states": {
            name: {
                "inputs": {"load": load},
                "actions": {
                    "allocate": {"reward": load, "next": None},
                    "defer": {"reward": -load, "next": None},
                },
            }
            for name, load, _probability in rows
        },
    }
    environment = PolicyEnvironment.from_dict(raw)
    dataset = ImitationDataset.from_dict({
        "schema": "decisiongraph.neural-demonstrations.v2",
        "cases": [
            {
                "id": name,
                "state": name,
                "environment_sha256": environment.fingerprint,
                "target": {"allocate": probability, "defer": 1 - probability},
            }
            for name, _load, probability in rows
        ],
    })
    return raw, environment, dataset


def service_selection_settings() -> ImitationSelectionSettings:
    return ImitationSelectionSettings(
        max_steps=24, eval_every=1, patience=5, min_delta=1e-6
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--verify-resume", action="store_true")
    options = parser.parse_args()
    torch.set_num_threads(1)
    spec, train_environment, training, validation_environment, validation = (
        service_data()
    )
    saved = (
        ImitationSelectionCheckpoint.load(options.resume) if options.resume else None
    )
    runner = ValidatedImitationTrainer(
        spec,
        training,
        [train_environment],
        validation,
        [validation_environment],
        service_selection_settings(),
        checkpoint=saved,
    )
    if saved is not None and options.verify_resume:
        runner.verify_checkpoint(saved)
    runner.fit(options.steps)
    checkpoint = runner.checkpoint()
    if options.save:
        checkpoint.save(options.save)
    result = {
        "completed_steps": runner.completed_steps,
        "selected_steps": checkpoint.selected.neural_checkpoint.completed_steps,
        "stop_reason": runner.stop_reason,
        "checkpoint_sha256": checkpoint.to_dict()["sha256"],
        "validation": [point.to_dict() for point in runner.validation_history],
    }
    if runner.stop_reason is not None:
        _, environment, third = third_service_data()
        result["holdout"] = runner.evaluate_selected(third, [environment]).to_dict()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
