import json
from copy import deepcopy
from pathlib import Path

import pytest

from decisiongraph import DecisionGraph, EvaluationError, FormatError, PolicyEnvironment
from decisiongraph.cli import main
from decisiongraph.composition import ModuleGraph
from decisiongraph.policy_optimizer import optimize_policy

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples/shared.modules.json"


@pytest.fixture
def declaration():
    return json.loads(_EXAMPLE.read_text())


def test_reused_definitions_share_parameters_and_keep_independent_paths(declaration):
    module = ModuleGraph.from_dict(declaration)
    data = {"x": 3, "y": 4}
    result = module.evaluate(data)
    assert result.outputs == {"pair_score": 63, "score": 127}
    scalar = DecisionGraph.from_dict(module.to_graph_dict())
    assert scalar.fingerprint == module.graph.fingerprint
    assert scalar.evaluate(data) == result
    assert len(result.steps) == 11
    assert set(module.parameters) == {"affine.offset", "affine.scale"}
    assert (
        len([item for item in module.provenance.values() if item.kind == "parameter"])
        == 2
    )
    assert {
        item.path
        for item in module.provenance.values()
        if item.module == "affine" and item.local == "shifted"
    } == {
        ("score", "decorate"),
        ("score", "pairing", "left_side"),
        ("score", "pairing", "right_side"),
    }
    assert set(module.provenance) == {step.node for step in result.steps}


def test_cli_compiles_directly_into_a_readable_graph(tmp_path, capsys):
    destination = tmp_path / "linked.json"
    assert main(["compile-modules", str(_EXAMPLE), str(destination)]) == 0
    report = json.loads(capsys.readouterr().out)
    graph = DecisionGraph.load(destination)
    assert report["entry"] == "score"
    assert report["graph_sha256"] == graph.fingerprint
    assert set(report["parameters"]) == {"affine.offset", "affine.scale"}
    assert graph.evaluate({"x": 3, "y": 4}).outputs["score"] == 127


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"schema": "decisiongraph.modules.v1"}, "schema must"),
        ({"modules": {}}, "requires 1 to"),
        ({"modules": []}, "module graph names must be an object"),
        ({"entry": "undeclared"}, "entry module .* is not declared"),
    ],
)
def test_manifest_rejects_invalid_top_level_contract(declaration, change, message):
    with pytest.raises(FormatError, match=message):
        ModuleGraph.from_dict({**declaration, **change})


def test_module_loader_reports_the_invalid_source_path(tmp_path, declaration):
    path = tmp_path / "broken.json"
    declaration["modules"]["pair"]["calls"][0]["module"] = "missing"
    path.write_text(json.dumps(declaration), encoding="utf-8")
    with pytest.raises(
        FormatError, match=r"broken.json: .*undeclared module 'missing'"
    ):
        ModuleGraph.load(path)


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        ("nodes", {"not": "an array"}, "nodes must be an array"),
        ("nodes", [None], "node must be an object"),
        ("nodes", [{"id": "ghost", "op": "input"}], "declare inputs"),
        (
            "nodes",
            [{"id": "scaled", "op": "multiply", "args": {}}],
            "args must be an array",
        ),
        ("inputs", {"x": 1}, "unknown type"),
        ("inputs", {"x": "complex"}, "unknown type"),
        ("outputs", {}, "at least one output"),
        ("outputs", {"value": "unknown"}, "references unknown value or call"),
    ],
)
def test_module_declarations_preserve_typed_graph_constraints(
    declaration, field, replacement, message
):
    declaration["modules"]["affine"][field] = replacement
    with pytest.raises(FormatError, match=message):
        ModuleGraph.from_dict(declaration)


def test_shared_parameter_gradients_match_closed_form_and_finite_difference(
    declaration,
):
    data = {"x": 3, "y": 4}
    module = ModuleGraph.from_dict(declaration)
    weights = {"score": 0.5, "pair_score": 2}
    actual = module.gradients(data, weights)
    assert actual == {"affine.offset": 48.5, "affine.scale": 196.5}

    def objective(parameter, change):
        changed = deepcopy(declaration)
        changed["modules"]["affine"]["parameters"][parameter] += change
        outputs = ModuleGraph.from_dict(changed).evaluate(data).outputs
        return sum(weights[name] * value for name, value in outputs.items())

    epsilon = 1e-5
    for name in ("scale", "offset"):
        difference = (objective(name, epsilon) - objective(name, -epsilon)) / (
            2 * epsilon
        )
        assert actual[f"affine.{name}"] == pytest.approx(difference, rel=1e-9)
    assert module.gradients(data, {"score": 1}, parameters=["affine.scale"]) == {
        "affine.scale": 173
    }


def test_reordering_declarations_preserves_flattening_and_provenance(declaration):
    original = ModuleGraph.from_dict(declaration)
    reordered = deepcopy(declaration)
    reordered["modules"] = dict(reversed(list(reordered["modules"].items())))
    for value in reordered["modules"].values():
        for field in ("nodes", "calls"):
            if field in value:
                value[field].reverse()
    same = ModuleGraph.from_dict(reordered)
    assert same.to_graph_dict() == original.to_graph_dict()
    assert same.graph.fingerprint == original.graph.fingerprint
    assert same.provenance == original.provenance
    detached = original.to_graph_dict()
    detached["nodes"].clear()
    assert len(original.to_graph_dict()["nodes"]) == 11


def test_module_can_run_independently_with_public_typed_ports(declaration):
    module = ModuleGraph.from_dict({**declaration, "entry": "affine"})
    assert module.graph.input_kinds == {"x": "number"}
    assert module.graph.output_kinds == {"value": "number"}
    assert module.evaluate({"x": 5}).outputs == {"value": 11}
    assert module.gradients({"x": 5}, {"value": 1}) == {
        "affine.offset": 1,
        "affine.scale": 5,
    }
    assert ModuleGraph.load(_EXAMPLE) == ModuleGraph.from_dict(declaration)


def test_gradient_of_one_output_skips_an_unrelated_discrete_branch(declaration):
    entry = declaration["modules"]["score"]
    score = entry["outputs"]["score"]
    entry["nodes"] = [
        {"id": "zero", "op": "literal", "value": 0},
        {"id": "negative", "op": "less_than", "args": [score, "zero"]},
        {"id": "clamp", "op": "select", "args": ["negative", "zero", score]},
    ]
    entry["outputs"]["branch"] = "clamp"
    module = ModuleGraph.from_dict(declaration)
    data = {"x": 3, "y": 4}
    assert module.gradients(data, {"score": 1, "branch": 0}) == {
        "affine.offset": 33,
        "affine.scale": 173,
    }
    with pytest.raises(FormatError, match="parameter-dependent branch condition"):
        module.gradients(data, {"branch": 1})


def test_existing_policy_optimizer_updates_one_parameter_used_by_all_calls(declaration):
    module = ModuleGraph.from_dict(declaration)
    environment = PolicyEnvironment.from_dict({
        "schema": "decisiongraph.policy-environment.v2",
        "initial": "start",
        "horizon": 1,
        "discount": 0,
        "states": {
            "start": {
                "inputs": {"x": 0, "y": 0},
                "actions": {
                    "score": {"reward": 0, "next": None},
                    "pair_score": {"reward": 1, "next": None},
                },
            },
        },
    })
    scale = module.parameters["affine.scale"]
    result = optimize_policy(
        module.to_graph_dict(),
        environment,
        {
            "schema": "decisiongraph.policy-optimizer.v2",
            "parameters": [scale],
            "iterations": 10,
            "learning_rate": 2,
        },
    )
    baseline = result.baseline.objective.expected_return
    assert baseline == pytest.approx(0.11920292202211755)
    assert result.baseline.objective.gradients[scale] == pytest.approx(
        -baseline * (1 - baseline)
    )
    assert result.selected.objective.expected_return > baseline
    assert result.selected.parameters[scale] < result.baseline.parameters[scale]


def test_wrong_port_types_and_outputs_fail_before_evaluation(declaration):
    changed = deepcopy(declaration)
    changed["modules"]["pair"]["inputs"]["left"] = "label"
    with pytest.raises(FormatError, match=r"left_side.*expects number, got label"):
        ModuleGraph.from_dict(changed)

    changed = deepcopy(declaration)
    changed["modules"]["score"]["calls"][0]["inputs"]["x"]["output"] = "missing"
    with pytest.raises(FormatError, match=r"pairing.*has no output 'missing'"):
        ModuleGraph.from_dict(changed)

    changed = deepcopy(declaration)
    changed["modules"]["pair"]["calls"][0]["inputs"] = {"wrong": "left"}
    with pytest.raises(FormatError, match=r"left_side.*input ports differ"):
        ModuleGraph.from_dict(changed)


def test_catches_module_recursion_local_dependency_cycles_and_name_collisions(
    declaration,
):
    changed = deepcopy(declaration)
    changed["modules"]["score"]["calls"][0]["module"] = "score"
    with pytest.raises(FormatError, match="module dependency graph contains a cycle"):
        ModuleGraph.from_dict(changed)

    changed = deepcopy(declaration)
    changed["modules"]["score"]["calls"][0]["inputs"]["x"] = {
        "call": "decorate",
        "output": "value",
    }
    with pytest.raises(FormatError, match="module 'score' contains a cycle"):
        ModuleGraph.from_dict(changed)

    changed = deepcopy(declaration)
    changed["modules"]["affine"]["parameters"]["x"] = 3
    with pytest.raises(FormatError, match="duplicate input, parameter, node or call"):
        ModuleGraph.from_dict(changed)


def test_replay_numeric_errors_and_invalid_cotangents(declaration):
    data = {"x": 3, "y": 4}
    module = ModuleGraph.from_dict(declaration)
    with pytest.raises(FormatError, match=r"cotangent.*finite"):
        module.gradients(data, {"score": float("inf")})
    with pytest.raises(FormatError, match="unknown module parameter"):
        module.gradients(data, {"score": 1}, parameters=["score.missing"])

    changed = deepcopy(declaration)
    changed["modules"]["affine"]["parameters"]["offset"] = 0
    changed["modules"]["affine"]["nodes"][1]["op"] = "divide"
    with pytest.raises(EvaluationError, match="division by zero") as error:
        ModuleGraph.from_dict(changed).evaluate(data)
    assert "shifted" in str(error.value)

    declaration["modules"]["affine"]["parameters"]["offset"] = float("nan")
    with pytest.raises(FormatError, match=r"offset.*finite"):
        ModuleGraph.from_dict(declaration)


def test_bounds_expansion_even_for_passthrough_calls_without_nodes():
    modules = {"leaf": {"inputs": {"x": "number"}, "outputs": {"value": "x"}}}
    target = "leaf"
    for index in range(13):
        name = f"batch_{index}"
        modules[name] = {
            "inputs": {"x": "number"},
            "calls": [
                {"id": "left", "module": target, "inputs": {"x": "x"}},
                {"id": "right", "module": target, "inputs": {"x": "x"}},
            ],
            "outputs": {"value": {"call": "left", "output": "value"}},
        }
        target = name
    with pytest.raises(FormatError, match=r"expansion exceeds .* instances"):
        ModuleGraph.from_dict({
            "schema": "decisiongraph.modules.v2",
            "entry": target,
            "modules": modules,
        })
