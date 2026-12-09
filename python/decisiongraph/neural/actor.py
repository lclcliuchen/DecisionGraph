"""A seeded PyTorch actor for typed local policy state inputs."""

from __future__ import annotations

import hashlib
import math
from types import MappingProxyType

import torch
from torch import nn
from torch.nn import functional

from decisiongraph.decision import EvaluationError
from decisiongraph.formats import encode
from decisiongraph.policy import PolicyDistribution, PolicyEnvironment
from decisiongraph.policy_records import MAX_POLICY_SEED
from decisiongraph.values import FormatError, integer

from .specification import ActorSpec
from .tensor_records import tensor_document

_MATRIX_RANK = 2


def encode_states(
    spec: ActorSpec, environment: PolicyEnvironment
) -> list[tuple[float, ...]]:
    if set(spec.actions) != set(environment.actions):
        raise FormatError("actor actions must match the environment action names")
    rows = []
    for name, state in environment.states.items():
        try:
            rows.append(spec.encode(state.inputs))
        except FormatError as error:
            raise FormatError(f"state {name!r}: {error}") from error
    return rows


def _masked_action_logits(
    logits: torch.Tensor, available: torch.Tensor | None = None
) -> torch.Tensor:
    if not torch.isfinite(logits).all().item():
        raise EvaluationError("actor logits are not finite")
    if available is None:
        return logits
    if (
        available.shape != logits.shape
        or available.dtype != torch.bool
        or available.device != logits.device
        or not available.any(dim=-1).all().item()
    ):
        raise FormatError(
            "action mask must match the logits and allow an action per state"
        )
    return logits.masked_fill(~available, -math.inf)


def action_probabilities(logits: torch.Tensor) -> torch.Tensor:
    return _masked_action_logits(logits).softmax(dim=-1)


class NeuralActor(nn.Module):
    """Dense tanh network with a categorical action head in CPU float64."""

    def __init__(self, spec: ActorSpec, *, seed: int):
        super().__init__()
        self.spec = spec
        seed = integer(seed, "actor seed", 0, MAX_POLICY_SEED)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        weights, biases = [], []
        for source, target in spec.layers:
            bound = 1 / math.sqrt(source)
            weights.append(
                nn.Parameter(
                    torch.empty(
                        (target, source), dtype=torch.float64, device="cpu"
                    ).uniform_(-bound, bound, generator=generator),
                )
            )
            biases.append(
                nn.Parameter(torch.zeros(target, dtype=torch.float64, device="cpu"))
            )
        self.weights = nn.ParameterList(weights)
        self.biases = nn.ParameterList(biases)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return one action-logit row per encoded state."""
        if inputs.ndim != _MATRIX_RANK or inputs.shape[1] != self.spec.input_width:
            raise FormatError(
                f"actor expects a matrix with {self.spec.input_width} features per row"
            )
        if inputs.device.type != "cpu" or inputs.dtype != torch.float64:
            raise FormatError("actor inputs must use CPU float64")
        activations = inputs
        for index, (weight, bias) in enumerate(
            zip(self.weights, self.biases, strict=True)
        ):
            activations = functional.linear(activations, weight, bias)
            if index < len(self.weights) - 1:
                activations = activations.tanh()
        return activations

    def weight_document(self) -> dict[str, object]:
        return tensor_document(dict(self.named_parameters()))

    @property
    def fingerprint(self) -> str:
        graph = {
            "schema": "decisiongraph.neural-weights.v2",
            "actor": self.spec.to_dict(),
            "weights": self.weight_document(),
        }
        return hashlib.sha256(encode(graph).encode("ascii")).hexdigest()

    def bind(self, environment: PolicyEnvironment) -> PolicyDistribution:
        """Freeze an environment's categorical probabilities for trace replay."""
        batch = torch.tensor(
            encode_states(self.spec, environment), dtype=torch.float64, device="cpu"
        )
        with torch.no_grad():
            values = action_probabilities(self(batch)).tolist()
        columns = {name: index for index, name in enumerate(self.spec.actions)}
        probabilities = {
            state: MappingProxyType({
                name: row[columns[name]] for name in environment.actions
            })
            for state, row in zip(environment.states, values, strict=True)
        }
        return PolicyDistribution(
            self.fingerprint, environment, MappingProxyType(probabilities)
        )
