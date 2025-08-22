"""Collect completed inventory cases and resume after isolated executor failures."""

import asyncio
import json
from pathlib import Path

from ldp.tooling import (
    AsyncWorkflowSuiteCheckpoint,
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowSuite,
    collect_tool_workflow_async,
    evaluate_tool_workflow_async,
    verify_tool_workflow_evaluation,
)
from ldp.tooling.protocol import ToolCall
from ldp.tooling.tools import ToolResult, ToolSpec

_CENTRAL_STARTER_PRICE = 12.0
_REGIONAL_STARTER_STOCK = 8.0


class InventoryExecutor:
    async def execute(self, tool: ToolSpec, call: ToolCall, /) -> ToolResult:
        if (
            tool.name == "price"
            and tool.entries.get("starter") == _CENTRAL_STARTER_PRICE
        ):
            return ToolResult(call.id, 0.0)
        if (
            tool.name == "stock"
            and tool.entries.get("starter") == _REGIONAL_STARTER_STOCK
        ):
            await asyncio.Event().wait()
        return tool.execute(call)


async def exercise() -> dict[str, object]:
    examples = Path(__file__).resolve().parent
    episode = ToolEpisode.from_dict(
        json.loads((examples / "inventory.workflow-episode.json").read_bytes())
    )
    workflow = ToolWorkflow.from_dict(
        json.loads((examples / "inventory.tool-workflow.json").read_bytes())
    )
    suite = ToolWorkflowSuite.from_dict(
        json.loads(
            (examples / "inventory.catalogs.tool-workflow-suite.json").read_bytes()
        )
    )
    inputs = episode, workflow, suite
    partial = await collect_tool_workflow_async(
        *inputs,
        executor=InventoryExecutor(),
        case_workers=4,
        tool_concurrency=4,
        tool_timeout=0.1,
    )
    serialized = json.dumps(partial.checkpoint.to_dict())
    checkpoint = AsyncWorkflowSuiteCheckpoint.from_dict(json.loads(serialized))
    report = await evaluate_tool_workflow_async(*inputs, resume=checkpoint)
    verify_tool_workflow_evaluation(*inputs, report.to_dict())
    return {"collection": partial.summary(), "recovered": report.summary()}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(exercise()), sort_keys=True))
