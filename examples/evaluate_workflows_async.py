"""Evaluate delivery workflows through a local asynchronous adapter."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ldp.formats import decode, encode
from ldp.tooling import (
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowSuite,
    evaluate_tool_workflow_async,
    verify_tool_workflow_evaluation,
)
from ldp.tooling.protocol import ToolCall
from ldp.tooling.tools import ToolResult, ToolSpec

_EXAMPLES = Path(__file__).resolve().parent


class CatalogExecutor:
    def __init__(self, pool: ThreadPoolExecutor):
        self._pool = pool

    async def execute(self, tool: ToolSpec, call: ToolCall, /) -> ToolResult:
        return await asyncio.get_running_loop().run_in_executor(
            self._pool, tool.execute, call
        )


def _read(name: str) -> object:
    return decode((_EXAMPLES / name).read_bytes())


async def main() -> None:
    episode = ToolEpisode.from_dict(_read("delivery.workflow-episode.json"))
    workflow = ToolWorkflow.from_dict(_read("delivery.batch.tool-workflow.json"))
    suite = ToolWorkflowSuite.from_dict(
        _read("delivery.selection-training.tool-workflow-suite.json")
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        report = await evaluate_tool_workflow_async(
            episode,
            workflow,
            suite,
            case_workers=2,
            executor=CatalogExecutor(pool),
            tool_concurrency=2,
        )
    verified = verify_tool_workflow_evaluation(
        episode, workflow, suite, report.to_dict()
    )
    print(encode(verified.summary()))


if __name__ == "__main__":
    asyncio.run(main())
