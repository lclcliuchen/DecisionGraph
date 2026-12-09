"""Run concurrent typed inference for a local neural checkpoint or seeded actor."""

import argparse
import asyncio
import json
from pathlib import Path

import torch

from decisiongraph import PolicyEnvironment
from decisiongraph.neural import AsyncNeuralActor, NeuralActor, NeuralCheckpoint, TrainerSpec

EXAMPLES = Path(__file__).resolve().parent


async def run(actor: NeuralActor, environment: PolicyEnvironment) -> dict[str, object]:
    states = tuple(environment.states.items())
    async with AsyncNeuralActor(actor, max_batch_size=2, max_pending=4) as worker:
        rows = await asyncio.gather(*[
            worker.predict(state.inputs, timeout=2) for _, state in states
        ])
    return {
        "actor_sha256": worker.actor_fingerprint,
        "actions": worker.spec.actions,
        "logits": {
            name: row.tolist() for (name, _), row in zip(states, rows, strict=True)
        },
        "stats": worker.stats().to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    options = parser.parse_args()
    torch.set_num_threads(1)
    if options.checkpoint is None:
        declaration = EXAMPLES / "service.neural.trainer.json"
        spec = TrainerSpec.from_dict(
            json.loads(declaration.read_text(encoding="utf-8"))
        )
        actor = NeuralActor(spec.actor, seed=spec.seed)
    else:
        raw = json.loads(options.checkpoint.read_text(encoding="utf-8"))
        actor = NeuralCheckpoint.from_dict(raw).actor()
    fixture = EXAMPLES / "service.neural.uncertain.json"
    environment = PolicyEnvironment.from_dict(
        json.loads(fixture.read_text(encoding="utf-8"))
    )
    print(json.dumps(asyncio.run(run(actor, environment)), indent=2))


if __name__ == "__main__":
    main()
