"""Evaluate delivery workflows through a local asynchronous adapter."""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from decisiongraph.formats import decode, encode
from decisiongraph.records import write_document
from decisiongraph.tooling import (
    AsyncWorkflowSuiteCheckpoint,
    ToolEpisode,
    ToolWorkflow,
    ToolWorkflowSuite,
    evaluate_tool_workflow_async,
    verify_tool_workflow_evaluation,
)
from decisiongraph.tooling.protocol import ToolCall
from decisiongraph.tooling.tools import ToolResult, ToolSpec
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parent
_MAX_DOCUMENT_BYTES = 32 * 1024 * 1024


class CatalogExecutor:
    def __init__(self, pool: ThreadPoolExecutor):
        self._pool = pool

    async def execute(self, tool: ToolSpec, call: ToolCall, /) -> ToolResult:
        return await asyncio.get_running_loop().run_in_executor(
            self._pool, tool.execute, call
        )


def _read(path: Path) -> object:
    with path.open("rb") as source:
        content = source.read(_MAX_DOCUMENT_BYTES + 1)
    if len(content) > _MAX_DOCUMENT_BYTES:
        raise FormatError(f"{path} exceeds the workflow document size limit")
    return decode(content)


async def main(checkpoint: Path | None, *, resume: bool) -> None:
    episode_path = _EXAMPLES / "delivery.workflow-episode.json"
    workflow_path = _EXAMPLES / "delivery.batch.tool-workflow.json"
    suite_path = _EXAMPLES / "delivery.selection-training.tool-workflow-suite.json"
    sources = {path.resolve() for path in (episode_path, workflow_path, suite_path)}
    if checkpoint is not None and checkpoint.resolve() in sources:
        raise FormatError("checkpoint output would overwrite a workflow input")
    episode = ToolEpisode.from_dict(_read(episode_path))
    workflow = ToolWorkflow.from_dict(_read(workflow_path))
    suite = ToolWorkflowSuite.from_dict(_read(suite_path))
    saved = (
        AsyncWorkflowSuiteCheckpoint.from_dict(_read(checkpoint))
        if resume and checkpoint is not None
        else None
    )

    def save(progress: AsyncWorkflowSuiteCheckpoint) -> None:
        assert checkpoint is not None
        write_document(checkpoint, progress.to_dict())

    with ThreadPoolExecutor(max_workers=1) as pool:
        report = await evaluate_tool_workflow_async(
            episode,
            workflow,
            suite,
            case_workers=2,
            executor=CatalogExecutor(pool),
            tool_concurrency=2,
            resume=saved,
            on_checkpoint=save if checkpoint is not None else None,
        )
    verified = verify_tool_workflow_evaluation(
        episode, workflow, suite, report.to_dict()
    )
    print(encode(verified.summary()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    command = parser.parse_args()
    if command.resume and command.checkpoint is None:
        parser.error("--resume requires --checkpoint")
    asyncio.run(main(command.checkpoint, resume=command.resume))
