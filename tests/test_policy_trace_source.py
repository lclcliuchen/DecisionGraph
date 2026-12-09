import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

import decisiongraph
from decisiongraph.policy_trace_source import open_trace_source
from decisiongraph.values import FormatError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def fifo(tmp_path):
    if not hasattr(os, "mkfifo"):
        pytest.skip("named pipes are unavailable on this host")
    path = tmp_path / "records.fifo"
    os.mkfifo(path)
    return path


def _launch(*arguments, cwd):
    package = Path(decisiongraph.__file__).resolve().parents[1]
    # All arguments name the local interpreter, test script, or fixtures.
    return subprocess.run(  # noqa: S603
        [sys.executable, "-S", "-P", *arguments],
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": str(package)},
        capture_output=True,
        timeout=5,
        check=False,
    )


def test_replay_refuses_named_pipe_without_waiting_for_writer(tmp_path, fifo):
    result = _launch(
        "-m",
        "decisiongraph",
        "replay-policy",
        str(_EXAMPLES / "service.policy.graph.json"),
        str(_EXAMPLES / "service.policy.environment.json"),
        str(fifo),
        cwd=tmp_path,
    )
    assert result.returncode == 1
    assert not result.stdout
    assert b"policy trace source must be a regular file" in result.stderr


def test_trace_checks_open_descriptor_after_regular_path_is_replaced(tmp_path, fifo):
    path = tmp_path / "regular.jsonl"
    path.write_bytes(b"{}\n")
    script = dedent("""
        import sys
        from pathlib import Path
        from decisiongraph import policy_trace_source as runtime
        from decisiongraph.values import FormatError

        source, pipe = map(Path, sys.argv[1:])
        native_open = runtime._open_trace_descriptor

        def open_after_replacement(name, flags):
            pipe.replace(source)
            return native_open(name, flags)

        runtime._open_trace_descriptor = open_after_replacement
        try:
            with runtime.open_trace_source(source, max_bytes=None):
                raise AssertionError("replacement FIFO admitted")
        except FormatError as error:
            print(error, file=sys.stderr)
            raise SystemExit(1) from error
        """)
    result = _launch("-c", script, str(path), str(fifo), cwd=tmp_path)
    assert result.returncode == 1
    assert not result.stdout
    assert b"policy trace source must be a regular file" in result.stderr


def test_regular_trace_source_allows_symlinks(tmp_path):
    path = tmp_path / "regular.jsonl"
    alias = tmp_path / "alias.jsonl"
    path.write_bytes(b"{}\n")
    try:
        alias.symlink_to(path)
    except OSError:
        pytest.skip("filesystem does not support trace symlinks")
    with open_trace_source(alias, max_bytes=3) as source:
        assert source.read() == b"{}\n"


def test_trace_source_rejects_directories(tmp_path):
    with (
        pytest.raises(FormatError, match="policy trace source must be a regular file"),
        open_trace_source(tmp_path, max_bytes=None),
    ):
        pytest.fail("directory was opened as a trace source")
