"""Train and resume a weighted local actor imitation experiment."""

import argparse
import json
from pathlib import Path

import torch

from decisiongraph import PolicyEnvironment
from decisiongraph.formats import decode
from decisiongraph.neural import (
    ImitationCheckpoint,
    ImitationDataset,
    ImitationTrainer,
    TrainerSpec,
)

EXAMPLES = Path(__file__).resolve().parent


def service_data(root: Path = EXAMPLES):
    """Use declared teaching labels for different training and holdout inputs."""
    training = PolicyEnvironment.from_dict(
        decode((root / "service.neural.uncertain.json").read_bytes())
    )
    holdout = PolicyEnvironment.from_dict(
        decode((root / "service.replay.shifted-holdout.json").read_bytes())
    )
    train_labels = (("request", 0.8, 1), ("served", 0.10, 2), ("waiting", 0.95, 1.5))
    heldout_labels = (
        ("intake", 0.65, 1),
        ("relieved", 0.07, 1),
        ("congested", 0.96, 1),
    )

    def labels(environment, entries):
        return ImitationDataset.from_dict({
            "schema": "decisiongraph.neural-demonstrations.v2",
            "cases": [
                {
                    "id": state,
                    "state": state,
                    "environment_sha256": environment.fingerprint,
                    "target": {"allocate": probability, "defer": 1 - probability},
                    "weight": confidence,
                }
                for state, probability, confidence in entries
            ],
        })

    spec = TrainerSpec.from_dict(
        decode((root / "service.neural.trainer.json").read_bytes())
    )
    return (
        spec,
        training,
        labels(training, train_labels),
        holdout,
        labels(holdout, heldout_labels),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--resume", type=Path)
    options = parser.parse_args()
    torch.set_num_threads(1)
    spec, environment, data, holdout_environment, holdout = service_data()
    checkpoint = ImitationCheckpoint.load(options.resume) if options.resume else None
    trainer = ImitationTrainer(spec, [environment], data, checkpoint=checkpoint)
    before = trainer.evaluate_holdout(holdout, [holdout_environment])
    trace = trainer.fit(options.steps)
    final = trainer.checkpoint()
    if options.save:
        final.save(options.save)
    print(
        json.dumps(
            {
                "completed_steps": trainer.completed_steps,
                "heldout_before": before.to_dict(),
                "heldout_after": trainer.evaluate_holdout(
                    holdout, [holdout_environment]
                ).to_dict(),
                "training": trainer.evaluate().to_dict(),
                "first_minibatch_loss": trace[0],
                "last_minibatch_loss": trace[-1],
                "checkpoint_sha256": final.to_dict()["sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
