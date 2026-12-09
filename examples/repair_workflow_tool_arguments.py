"""Replay a prompt repair for an incorrect inventory tool argument."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from decisiongraph.formats import decode, encode
from decisiongraph.tooling import (
    ToolEpisode,
    ToolTranscript,
    ToolWorkflow,
    ToolWorkflowSuite,
    bind_tool_workflow,
    bind_tool_workflow_suite,
    capture_tool_workflow_evaluation,
    evaluate_tool_workflow,
    run_tool_episode,
)
from decisiongraph.tooling.evaluation import ToolReplyCache, evaluate_tools
from decisiongraph.tooling.evaluation_data import PromptVariant
from decisiongraph.tooling.prompt_repair import (
    PromptRepairSettings,
    ToolPromptRepair,
    propose_tool_prompts,
    repair_tool_prompts,
    verify_tool_prompt_repair,
)
from decisiongraph.tooling.workflow_suite import WorkflowCase

_EXAMPLES = Path(__file__).resolve().parent


def _read(name: str) -> object:
    return decode((_EXAMPLES / name).read_bytes())


def _record(
    episode: ToolEpisode,
    workflow: ToolWorkflow,
    case: WorkflowCase,
    prompt: PromptVariant | None,
) -> tuple[ToolEpisode, ToolTranscript]:
    bound = bind_tool_workflow(
        replace(episode, id=case.id), workflow, dict(case.inputs)
    )
    effective = prompt.apply(bound.episode) if prompt is not None else bound.episode
    return effective, run_tool_episode(effective, bound.transport())


def repair_inventory_arguments() -> ToolPromptRepair:
    episode = ToolEpisode.from_dict(_read("inventory.workflow-episode.json"))
    doc = decode((_EXAMPLES / "inventory.tool-workflow.json").read_bytes())
    doc["input_message"] = [
        "Quote ",
        {"input": "quantity"},
        " units of ",
        {"input": "product"},
        ".",
    ]
    repaired = ToolWorkflow.from_dict(doc)
    check_quantity = next(
        step for step in doc["steps"] if step.get("tool") == "eligible"
    )
    check_quantity["arguments"]["quantity"] = 1
    baseline = ToolWorkflow.from_dict(doc)

    suite = ToolWorkflowSuite.from_dict(
        _read("inventory.tool-contracts.tool-workflow-suite.json")
    )
    train_case, holdout_case = suite.cases
    training = replace(suite, id="inventory-argument-training", cases=(train_case,))
    holdout = replace(suite, id="inventory-argument-holdout", cases=(holdout_case,))
    report = evaluate_tool_workflow(episode, baseline, training)
    source = capture_tool_workflow_evaluation(
        episode, baseline, training, report.to_dict()
    )
    native_training = bind_tool_workflow_suite(episode, baseline, training)
    native_holdout = bind_tool_workflow_suite(episode, baseline, holdout)
    native_baseline = evaluate_tools(native_training, source).to_dict()
    settings = PromptRepairSettings(
        model_turn_budget=20, tool_call_budget=16, max_candidates=3
    )
    [proposal] = propose_tool_prompts(
        settings, native_training, native_baseline, source
    ).repairs
    trials = ToolReplyCache.capture((
        _record(episode, baseline, train_case, None),
        _record(episode, baseline, holdout_case, None),
        _record(episode, repaired, train_case, proposal.variant),
        _record(episode, repaired, holdout_case, proposal.variant),
    ))
    arguments = (
        settings,
        native_training,
        native_holdout,
        native_baseline,
        source,
        trials,
    )
    result = repair_tool_prompts(*arguments)
    return verify_tool_prompt_repair(*arguments, result.to_dict())


if __name__ == "__main__":
    print(encode(repair_inventory_arguments().summary()))
