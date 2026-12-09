import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from decisiongraph import cli
from decisiongraph.values import FormatError


def test_bounded_json_accepts_the_limit_and_checks_duplicate_fields(
    tmp_path, monkeypatch
):
    path = tmp_path / "document.json"
    raw = b'{"check": true}\n'
    monkeypatch.setattr(cli, "_MAX_TOOL_DOCUMENT_BYTES", len(raw))
    path.write_bytes(raw)
    assert cli._read_bounded_json(path, label="fixture") == {"check": True}
    path.write_bytes(raw + b" ")
    with pytest.raises(FormatError, match="fixture exceeds 16 bytes"):
        cli._read_bounded_json(path, label="fixture")
    path.write_bytes(b'{"a":1,"a":2}')
    with pytest.raises(FormatError, match="duplicate JSON field 'a'"):
        cli._read_bounded_json(path, label="fixture")


@pytest.mark.parametrize("oversized", [False, True])
def test_bounded_json_reads_past_the_original_size_hint(
    tmp_path, monkeypatch, oversized
):
    path = tmp_path / "growing.json"
    path.write_bytes(b'{"status":')
    tail = b'"ready"}'
    if oversized:
        tail += b" " * 32
    original = os.fstat
    calls = []

    def growing_file(descriptor):
        info = original(descriptor)
        calls.append(info.st_size)
        with path.open("ab") as writer:
            writer.write(tail)
        return info

    monkeypatch.setattr(cli, "_MAX_TOOL_DOCUMENT_BYTES", 32)
    monkeypatch.setattr(os, "fstat", growing_file)
    if oversized:
        with pytest.raises(FormatError, match="fixture exceeds 32 bytes"):
            cli._read_bounded_json(path, label="fixture")
    else:
        assert cli._read_bounded_json(path, label="fixture") == {"status": "ready"}
    assert calls == [len(b'{"status":')]


@pytest.mark.parametrize("oversized", [False, True])
def test_bounded_json_keeps_the_limit_for_a_pipe(monkeypatch, oversized):
    data = b"{ }"
    reader, writer = os.pipe()
    with os.fdopen(reader, "rb") as incoming, os.fdopen(writer, "wb") as outgoing:
        outgoing.write(data + (b" " if oversized else b""))
        outgoing.close()
        path = Mock(spec=Path)
        path.open.return_value = incoming
        monkeypatch.setattr(cli, "_MAX_TOOL_DOCUMENT_BYTES", len(data))
        if oversized:
            with pytest.raises(FormatError, match="fixture exceeds 3 bytes"):
                cli._read_bounded_json(path, label="fixture")
        else:
            assert cli._read_bounded_json(path, label="fixture") == {}
