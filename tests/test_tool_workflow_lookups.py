import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest

from decisiongraph.experiment import ReplayMismatchError
from decisiongraph.tooling import (
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowSuite,
    ToolWorkflowSuiteProgress,
    bind_tool_workflow_suite,
    capture_tool_workflow_evaluation,
    complete_tool_workflow_suite,
    evaluate_tool_workflow,
    evaluate_tool_workflow_async,
    iter_tool_workflow_suite,
    verify_tool_workflow_evaluation,
    verify_tool_workflow_suite_progress,
)
from decisiongraph.tooling.evaluation import ToolReplyCache, evaluate_tools
from decisiongraph.tooling.tools import ToolSpec
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(name):
    return json.loads((_EXAMPLES / name).read_bytes())


def _catalog_cases():
    inputs = {"product": "starter", "quantity": 6}
    stock = {"tool": "stock", "arguments": {"key": "starter"}, "value": 12}
    price = {"tool": "price", "arguments": {"key": "starter"}, "value": 12}
    eligible = {
        "tool": "eligible",
        "arguments": {"stock": 12, "quantity": 6},
        "value": True,
    }
    multiply = {"tool": "multiply", "arguments": {"left": 12, "right": 6}, "value": 72}
    return {
        "schema": "decisiongraph.tool-workflow-suite.v2",
        "id": "inventory-catalogs",
        "cases": [
            {
                "id": "standard",
                "inputs": inputs,
                "expected_final": "Order total: 72.0.",
                "expected_calls": [stock, eligible, price, multiply],
            },
            {
                "id": "premium",
                "inputs": inputs,
                "lookup_entries": {"stock": {"starter": 8}, "price": {"starter": 19}},
                "expected_final": "Order total: 114.0.",
                "expected_calls": [
                    {**stock, "value": 8},
                    {**eligible, "arguments": {"stock": 8, "quantity": 6}},
                    {**price, "value": 19},
                    {**multiply, "arguments": {"left": 19, "right": 6}, "value": 114},
                ],
            },
            {
                "id": "missing-price",
                "inputs": inputs,
                "lookup_entries": {"price": {"sensor": 9.5}},
                "expected_final": "Price is unavailable.",
                "expected_calls": [
                    stock,
                    eligible,
                    {
                        "tool": "price",
                        "arguments": {"key": "starter"},
                        "error": "unknown_key",
                    },
                ],
            },
            {
                "id": "sold-out",
                "inputs": inputs,
                "lookup_entries": {"stock": {"starter": 0}},
                "expected_final": "Product is out of stock.",
                "expected_calls": [{**stock, "value": 0}],
            },
        ],
    }


@pytest.fixture
def inventory():
    return (
        ToolEpisode.from_dict(_read("inventory.workflow-episode.json")),
        ToolWorkflow.from_dict(_read("inventory.tool-workflow.json")),
        ToolWorkflowSuite.from_dict(_catalog_cases()),
    )


def test_case_local_lookups_bind_native_records_and_preserve_the_shared_episode(
    inventory,
):
    episode, workflow, suite = inventory
    original = episode.to_dict()
    report = evaluate_tool_workflow(*inventory)
    assert report.metrics().matches == 4
    assert report.metrics().model_turns == 16
    assert report.metrics().tool_calls == 12
    assert report.metrics().tool_errors == 1
    assert episode.to_dict() == original
    assert suite == ToolWorkflowSuite.from_dict(suite.to_dict())
    assert suite.cases[1].lookup_overrides["price"].entries == {"starter": 19.0}
    assert "lookup_entries" not in suite.cases[0].to_dict()
    assert verify_tool_workflow_evaluation(*inventory, report.to_dict()) == report

    native = bind_tool_workflow_suite(*inventory)
    captured = capture_tool_workflow_evaluation(*inventory, report.to_dict())
    cache = ToolReplyCache.from_dict(captured.to_dict())
    observed = evaluate_tools(native, cache)
    assert observed.metrics == report.metrics()
    assert [row.transcript for row in observed.records] == [
        result.trace.transcript for result in report.results
    ]
    requests = {
        row.transcript.attempts[0].request_fingerprint for row in observed.records
    }
    assert len(requests) == 1
    premium = native.cases[1].episode
    assert premium.tools[2].entries == {"starter": 19.0}
    assert premium.tools[2].model_definition() == episode.tools[2].model_definition()
    assert premium.fingerprint != replace(episode, id=premium.id).fingerprint
    changed = _catalog_cases()
    changed["cases"][1]["lookup_entries"]["price"]["starter"] = 20
    other = ToolWorkflowSuite.from_dict(changed)
    with pytest.raises(ReplayMismatchError, match="evaluation inputs differ"):
        verify_tool_workflow_evaluation(episode, workflow, other, report.to_dict())


def test_parallel_cases_open_distinct_catalogs_at_the_same_time(inventory):
    async def run():
        arrivals = []
        release = asyncio.Event()

        class GatedCatalog:
            async def execute(self, tool, call, /):
                if tool.name == "stock":
                    arrivals.append(tool.entries["starter"])
                    if len(arrivals) == 4:
                        release.set()
                    await release.wait()
                return tool.execute(call)

        report = await asyncio.wait_for(
            evaluate_tool_workflow_async(
                *inventory, case_workers=4, tool_concurrency=4, executor=GatedCatalog()
            ),
            timeout=3,
        )
        return arrivals, report

    arrivals, report = asyncio.run(run())
    assert sorted(arrivals) == [0, 8, 12, 12]
    assert report.to_dict() == evaluate_tool_workflow(*inventory).to_dict()


def test_resume_replays_the_same_tool_data_inside_the_second_case(inventory):
    saved = list(iter_tool_workflow_suite(*inventory, max_new_attempts=6))[-1]
    assert len(saved.cases) == 2
    assert len(saved.cases[1].attempts) == 1
    assert saved.cases[1].attempts[0].tool_results[0].value == 8
    restored = ToolWorkflowSuiteProgress.from_dict(saved.to_dict())
    assert restored == saved
    verify_tool_workflow_suite_progress(*inventory, restored)
    complete = list(
        iter_tool_workflow_suite(*inventory, resume=restored, max_new_attempts=16)
    )[-1]
    assert complete_tool_workflow_suite(*inventory, complete).to_dict() == (
        evaluate_tool_workflow(*inventory).to_dict()
    )
    episode, workflow, _suite = inventory
    changed = _catalog_cases()
    changed["cases"][1]["lookup_entries"]["stock"]["starter"] = 10
    with pytest.raises(ReplayMismatchError, match="checkpoint inputs differ"):
        verify_tool_workflow_suite_progress(
            episode, workflow, ToolWorkflowSuite.from_dict(changed), restored
        )


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        (None, "nonempty bounded object"),
        ({}, "nonempty bounded object"),
        ({"price": {}}, "entries must contain"),
        ({"price": {"starter": float("inf")}}, "finite number"),
        ({"price": {str(key): "x" * 4096 for key in range(65)}}, "entries exceed"),
    ],
)
def test_lookup_entry_parser_validates_bounds(entries, message):
    raw = _catalog_cases()
    raw["cases"][1]["lookup_entries"] = entries
    with pytest.raises(FormatError, match=message):
        ToolWorkflowSuite.from_dict(raw)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"unknown": {"starter": 19}}, "requires a declared lookup tool"),
        ({"multiply": {"starter": 19}}, "requires a declared lookup tool"),
        ({"price": {"starter": True}}, "undeclared result type"),
    ],
)
def test_invalid_catalog_fails_before_an_earlier_case_dispatches(
    inventory,
    monkeypatch,
    override,
    message,
):
    episode, workflow, _suite = inventory
    raw = _catalog_cases()
    raw["cases"][1]["lookup_entries"] = override
    suite = ToolWorkflowSuite.from_dict(raw)

    def fail(*_args):
        pytest.fail("a tool executed before the suite's catalogs were validated")

    monkeypatch.setattr(ToolSpec, "execute", fail)
    with pytest.raises(FormatError, match=message):
        evaluate_tool_workflow(episode, workflow, suite)


def test_catalog_can_narrow_the_possible_types_of_a_declared_lookup():
    raw = _read("inventory.workflow-episode.json")
    raw["tools"] = [
        {
            "name": "stock",
            "operation": "lookup",
            "entries": {"manual": True, "automatic": 2},
        },
    ]
    episode = ToolEpisode.from_dict(raw)
    workflow = ToolWorkflow.from_dict({
        "schema": "decisiongraph.tool-workflow.v2",
        "start": "stock",
        "inputs": {"key": "label"},
        "steps": [
            {
                "id": "stock",
                "tool": "stock",
                "arguments": {"key": {"input": "key"}},
                "next": "automatic",
                "on_error": "unavailable",
                "branches": [{"equals": True, "next": "manual"}],
            },
            {"id": "automatic", "answer": ["Automatic."]},
            {"id": "manual", "answer": ["Manual."]},
            {"id": "unavailable", "answer": ["Unavailable."]},
        ],
    })
    suite = ToolWorkflowSuite.from_dict({
        "schema": "decisiongraph.tool-workflow-suite.v2",
        "id": "modes",
        "cases": [
            {
                "id": "automatic-only",
                "inputs": {"key": "automatic"},
                "lookup_entries": {"stock": {"automatic": 4}},
                "expected_final": "Automatic.",
                "expected_calls": [{"tool": "stock", "value": 4}],
            }
        ],
    })
    assert evaluate_tool_workflow(episode, workflow, suite).metrics().matches == 1
