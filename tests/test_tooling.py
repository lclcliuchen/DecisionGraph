import io
import json
import tempfile
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch

import pytest

from decisiongraph import FormatError, ReplayMismatch
from decisiongraph.cli import main
from decisiongraph.tooling import (
    ChatCompletionsTransport,
    FixtureTransport,
    ModelError,
    ModelErrorCode,
    StopReason,
    ToolEpisode,
    ToolTranscript,
    run_tool_episode,
    verify_tool_episode,
)
from decisiongraph.tooling.tools import ToolResult, ToolSpec

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
EPISODE = EXAMPLES / "catalog.tool-episode.json"
FIXTURE = EXAMPLES / "catalog.tool-fixture.json"


def call(name, arguments, identifier="call-X"):
    return {
        "id": identifier,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def reply(*calls, text=None, finish=None, refusal=None):
    message = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = list(calls)
    if refusal is not None:
        message["refusal"] = refusal
    return {
        "finish_reason": finish or ("tool_calls" if calls else "stop"),
        "message": message,
    }


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ({"ok": False, "error": "unrecognized"}, "unknown tool result error"),
        ({"ok": 1, "value": "number"}, "ok must be a boolean"),
        ({"ok": True, "value": "x" * 4097}, "tool result value exceeds"),
    ],
)
def test_tool_result_rejects_invalid_wires(payload, error):
    with pytest.raises(FormatError, match=error):
        ToolResult.from_dict({"call_id": "result", **payload})


def test_empty_lookup_catalog_is_rejected_before_dispatch():
    with pytest.raises(FormatError, match="entries must contain 1 to 128 keys"):
        ToolSpec.from_dict({"name": "catalog", "operation": "lookup", "entries": {}})


def test_evaluation_commands_write_and_verify_reports(tmp_path, capsys):
    fixtures = str(EXAMPLES / "catalog.tool-reply-cache.json")
    training = str(EXAMPLES / "catalog.training.tool-suite.json")
    holdout = str(EXAMPLES / "catalog.holdout.tool-suite.json")
    settings = str(EXAMPLES / "catalog.prompt-search.json")
    evaluation = str(tmp_path / "evaluation.json")
    search = str(tmp_path / "search.json")

    def command(*args):
        assert main(args) == 0
        return json.loads(capsys.readouterr().out)

    summary = command("tool-evaluate", training, fixtures, evaluation)
    assert summary["cases"] == 2
    assert summary["matches"] == 0
    assert (
        command("replay-tool-evaluation", training, evaluation, "--fixtures", fixtures)
        == summary
    )
    chosen = command("prompt-search", settings, training, holdout, fixtures, search)
    assert chosen["selected"] == "use-catalog"
    assert (
        command("replay-prompt-search", settings, training, holdout, search) == chosen
    )

    input_copy = tmp_path / "training.json"
    original = Path(training).read_bytes()
    input_copy.write_bytes(original)
    assert main(("tool-evaluate", str(input_copy), fixtures, str(input_copy))) == 1
    assert "output would overwrite input" in capsys.readouterr().err
    assert input_copy.read_bytes() == original


class Probe:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.requests = []

    def complete(self, request):
        self.requests.append(request.to_dict())
        response = next(self.replies)
        if isinstance(response, ModelError):
            raise response
        return response


class TestToolEpisode:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.raw = json.loads(EPISODE.read_text())
        self.episode = ToolEpisode.from_dict(self.raw)
        self.fixture = json.loads(FIXTURE.read_text())

    def spec(self, **limits):
        self.raw["limits"].update(limits)
        return ToolEpisode.from_dict(self.raw)

    def test_fixture_records_request_association_and_reproduces_two_tool_turns(self):
        transport = FixtureTransport.from_dict(self.fixture)
        recorded = run_tool_episode(self.episode, transport)
        assert recorded.stop_reason == StopReason.COMPLETED
        assert recorded.summary()["final_text"] == "The total is 72."
        assert recorded.summary()["model_turns"] == 3
        assert recorded.summary()["tool_calls"] == 2
        assert [part.request_fingerprint for part in recorded.attempts] == [
            step["request_sha256"] for step in self.fixture["steps"]
        ]
        assert recorded.attempts[0].tool_results[0].value == 12
        assert recorded.attempts[1].tool_results[0].value == 72
        verify_tool_episode(self.episode, ToolTranscript.from_dict(recorded.to_dict()))

        transport = Probe(*(item["reply"] for item in self.fixture["steps"]))
        run_tool_episode(self.episode, transport)
        first, second, third = transport.requests
        assert first["model"] == "fixture-catalog"
        assert first["stream"] is False
        assert first["n"] == 1
        assert first["max_completion_tokens"] == 1024
        assert "starter-kit" not in json.dumps(first["tools"])
        assert first["tools"][0]["function"]["strict"] is True
        assert (
            first["tools"][0]["function"]["parameters"]["additionalProperties"] is False
        )
        assert [message["role"] for message in second["messages"]] == [
            "system",
            "user",
            "assistant",
            "tool",
        ]
        assert third["messages"][-1]["tool_call_id"] == "call-total"
        assert json.loads(third["messages"][-1]["content"]) == {"ok": True, "value": 72}

    def test_parse_rejects_unknown_operations_and_undeclared_roles(self, subtests):
        for transform, expected in (
            (
                lambda raw: raw["tools"][0].update(operation="unknown"),
                "unknown operation",
            ),
            (lambda raw: raw["tools"].append(raw["tools"][0]), "unique"),
            (lambda raw: raw["messages"][-1].update(role="assistant"), "roles"),
            (lambda raw: raw["messages"].remove(raw["messages"][-1]), "require user"),
            (lambda raw: raw["limits"].update(model_turns=True), "must be an integer"),
        ):
            document = deepcopy(self.raw)
            transform(document)
            with (
                subtests.test(expected=expected),
                pytest.raises(FormatError, match=expected),
            ):
                ToolEpisode.from_dict(document)

    def test_model_turn_ceiling_counts_attempts_and_stops_before_an_extra_request(self):
        episode = self.spec(model_turns=1)
        transport = Probe(
            reply(call("multiply", '{"left":3,"right":2}')), reply(text="extra")
        )
        trace = run_tool_episode(episode, transport)
        assert trace.stop_reason == StopReason.MODEL_TURNS
        assert len(transport.requests) == 1
        assert trace.summary()["tool_calls"] == 1
        verify_tool_episode(episode, trace)

    def test_whole_batch_is_refused_if_call_budget_cannot_cover_it(self):
        episode = self.spec(tool_calls=1)
        transport = Probe(
            reply(call("multiply", "{}", "first"), call("multiply", "{}", "second"))
        )
        trace = run_tool_episode(episode, transport)
        assert trace.stop_reason == StopReason.TOOL_CALLS
        assert trace.summary()["tool_calls"] == 0
        assert trace.attempts[0].tool_results == ()
        verify_tool_episode(episode, trace)

    def test_batch_returns_all_results_in_call_order(self):
        self.raw["tools"].append({"name": "add", "operation": "add"})
        episode = self.spec(tool_calls=2)
        tape = Probe(
            reply(
                call("add", '{"left":7,"right":5}', "sum-first"),
                call("unit_price", '{"key":"starter-kit"}', "lookup-second"),
            ),
            reply(text="Both equal 12."),
        )
        trace = run_tool_episode(episode, tape)
        assert trace.stop_reason == StopReason.COMPLETED
        pair = tape.requests[1]["messages"][-2:]
        assert [result["tool_call_id"] for result in pair] == [
            "sum-first",
            "lookup-second",
        ]
        assert [json.loads(result["content"])["value"] for result in pair] == [12, 12]
        verify_tool_episode(episode, trace)

    def test_tool_failure_ceiling_stops_before_later_calls_in_the_same_reply(self):
        episode = self.spec(tool_errors=1)
        transport = Probe(
            reply(
                call("multiply", '{"left":true,"right":2}', "first"),
                call("multiply", '{"left":3,"right":2}', "second"),
            )
        )
        trace = run_tool_episode(episode, transport)
        assert trace.stop_reason == StopReason.TOOL_ERRORS
        assert trace.summary()["tool_calls"] == 1
        assert trace.attempts[0].tool_results[0].error == "invalid_arguments"
        verify_tool_episode(episode, trace)

    def test_invalid_arguments_and_unknown_tools_are_typed_errors_while_below_ceiling(
        self,
    ):
        errors = [
            call("multiply", '{"left":2,"left":3,"right":2}', "duplicate"),
            call("multiply", '{"left":1,"right":true}', "boolean"),
            call("multiply", '{"left":1e300,"right":1e300}', "overflow"),
            call("unit_price", '{"key":"missing"}', "miss"),
            call("not_declared", "{}", "unknown"),
        ]
        episode = self.spec(tool_calls=5, tool_errors=6)
        tape = Probe(reply(*errors), reply(text="Unpriced."))
        record = run_tool_episode(episode, tape)
        assert record.stop_reason == StopReason.COMPLETED
        assert record.summary()["tool_errors"] == 5
        assert [
            json.loads(message["content"])["error"]
            for message in tape.requests[-1]["messages"][-5:]
        ] == [
            "invalid_arguments",
            "invalid_arguments",
            "nonfinite_result",
            "unknown_key",
            "unknown_tool",
        ]
        verify_tool_episode(episode, record)

    def test_transport_retries_same_request_and_respects_cumulative_error_limit(self):
        episode = self.spec(model_retries=1)
        transport = Probe(
            ModelError(ModelErrorCode.HTTP),
            reply(call("multiply", '{"left":1,"right":2}')),
            ModelError(ModelErrorCode.TRANSPORT),
            reply(text="too late"),
        )
        trace = run_tool_episode(episode, transport)
        assert trace.stop_reason == StopReason.MODEL_ERRORS
        assert trace.summary()["model_turns"] == 3
        assert trace.summary()["model_errors"] == 2
        assert (
            trace.attempts[0].request_fingerprint
            == trace.attempts[1].request_fingerprint
        )
        assert (
            trace.attempts[1].request_fingerprint
            != trace.attempts[2].request_fingerprint
        )
        verify_tool_episode(episode, trace)

    def test_duplicate_call_ids_are_protocol_errors_with_no_tool_execution(
        self, subtests
    ):
        duplicate = call("multiply", '{"left":2,"right":3}')
        for responses, executed in (
            ((reply(duplicate, duplicate),), 0),
            ((reply(duplicate), reply(duplicate)), 1),
        ):
            with subtests.test(executed=executed):
                trace = run_tool_episode(self.episode, Probe(*responses))
                assert trace.stop_reason == StopReason.MODEL_ERRORS
                assert trace.summary()["tool_calls"] == executed
                assert trace.attempts[-1].error == ModelErrorCode.INVALID_REPLY
                verify_tool_episode(self.episode, trace)

    def test_terminal_responses_do_not_dispatch_partial_calls(self, subtests):
        for response, expected in (
            (reply({"partial": "call"}, finish="length"), StopReason.LENGTH),
            (
                reply(call("multiply", "{}"), finish="content_filter"),
                StopReason.FILTERED,
            ),
            (reply(refusal="I cannot respond."), StopReason.REFUSED),
        ):
            with subtests.test(expected=expected):
                record = run_tool_episode(self.episode, Probe(response))
                assert record.stop_reason == expected
                assert record.summary()["tool_calls"] == 0
                assert record.summary()["final_text"] is None
                verify_tool_episode(self.episode, record)

    def test_fixture_wrong_request_and_exhaustion_are_distinct(self):
        wrong = deepcopy(self.fixture)
        wrong["steps"][0]["request_sha256"] = "0" * 64
        actual = run_tool_episode(self.episode, FixtureTransport.from_dict(wrong))
        assert actual.attempts[0].error == ModelErrorCode.FIXTURE_REQUEST
        assert actual.summary()["tool_calls"] == 0
        fixture = {**self.fixture, "steps": self.fixture["steps"][:1]}
        actual = run_tool_episode(self.episode, FixtureTransport.from_dict(fixture))
        assert actual.attempts[1].error == ModelErrorCode.FIXTURE_END
        verify_tool_episode(self.episode, actual)

    def test_replay_rejects_altered_types_values_requests_and_terminal_status(
        self, subtests
    ):
        episode = self.spec(model_turns=1)
        result = run_tool_episode(
            episode, Probe(reply(call("multiply", '{"left":1,"right":1}')))
        )
        doc = result.to_dict()
        for changed_value in (True, 2):
            changed = deepcopy(doc)
            changed["attempts"][0]["tool_results"][0]["value"] = changed_value
            with subtests.test(value=changed_value), pytest.raises(ReplayMismatch):
                verify_tool_episode(episode, ToolTranscript.from_dict(changed))
        changed = deepcopy(doc)
        changed["attempts"][0]["request_sha256"] = "0" * 64
        with pytest.raises(ReplayMismatch, match="request fingerprint"):
            verify_tool_episode(episode, ToolTranscript.from_dict(changed))
        changed = {**doc, "stop_reason": "completed"}
        with pytest.raises(ReplayMismatch, match="stopping point"):
            verify_tool_episode(episode, ToolTranscript.from_dict(changed))
        with pytest.raises(ReplayMismatch, match="identity"):
            verify_tool_episode(self.episode, result)

    def test_request_limit_stops_before_sending_any_bytes(self):
        transport = Probe()
        with patch("decisiongraph.tooling.episode.MAX_REQUEST_BYTES", 1):
            trace = run_tool_episode(self.episode, transport)
            assert trace.stop_reason == StopReason.REQUEST_LIMIT
            assert transport.requests == []
            verify_tool_episode(self.episode, trace)

    def test_cli_writes_and_replays_transcript_and_protects_inputs(self):
        def invoke(*args):
            output, error = io.StringIO(), io.StringIO()
            with redirect_stdout(output), redirect_stderr(error):
                result = main([str(argument) for argument in args])
            return (
                result,
                json.loads(output.getvalue()) if result == 0 else None,
                error.getvalue(),
            )

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "record.json"
            code, run, err = invoke("tool-run", EPISODE, path, "--fixture", FIXTURE)
            assert (code, err) == (0, "")
            assert run["stop_reason"] == "completed"
            code, replay, err = invoke("replay-tools", EPISODE, path)
            assert (code, err) == (0, "")
            assert replay == {"verified": 1, **run}
            code, _, err = invoke("tool-run", EPISODE, FIXTURE, "--fixture", FIXTURE)
            assert code == 1
            assert "overwrite input" in err
            code, _, err = invoke(
                "tool-run",
                EPISODE,
                path,
                "--fixture",
                FIXTURE,
                "--api-key-env",
                "TOKEN",
            )
            assert code == 1
            assert "require --base-url" in err


def envelope(response):
    return json.dumps({
        "object": "chat.completion",
        "choices": [{"index": 0, **response}],
    }).encode()


@contextmanager
def server_with(*responses):
    queue = iter(responses)
    observed = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = self.rfile.read(int(self.headers["Content-Length"]))
            observed.append((
                self.path,
                self.headers.get("Authorization"),
                json.loads(payload),
            ))
            status, body, headers = next(queue)
            self.send_response(status)
            for name, value in {
                "Content-Type": "application/json",
                "Content-Length": str(len(body)),
                **headers,
            }.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", observed
        finally:
            server.shutdown()
            thread.join()


class TestChatCompletions:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.episode = ToolEpisode.from_dict(json.loads(EPISODE.read_text()))

    def test_loopback_transport_sends_associated_tool_message_and_excludes_bearer_from_trace(
        self,
    ):
        responses = (
            (200, envelope(reply(call("multiply", '{"left":6,"right":2}'))), {}),
            (200, envelope(reply(text="It equals 12.")), {}),
        )
        with server_with(*responses) as (base, observed):
            transport = ChatCompletionsTransport(
                base, api_key="dummy-loopback-test", timeout=2
            )
            record = run_tool_episode(self.episode, transport)
        assert record.stop_reason == StopReason.COMPLETED
        assert record.summary()["final_text"] == "It equals 12."
        assert [(path, auth) for path, auth, _ in observed] == [
            ("/v1/chat/completions", "Bearer dummy-loopback-test")
        ] * 2
        outgoing = observed[-1][-1]["messages"]
        assert outgoing[-1]["tool_call_id"] == outgoing[-2]["tool_calls"][0]["id"]
        assert json.loads(outgoing[-1]["content"]) == {"ok": True, "value": 12}
        assert "dummy-loopback-test" not in json.dumps(record.to_dict())
        verify_tool_episode(self.episode, record)

    def test_redirect_does_not_follow_location_with_credentials(self):
        with server_with((302, b"", {"Location": "/elsewhere"})) as (base, observed):
            record = run_tool_episode(
                self.episode,
                ChatCompletionsTransport(
                    base, api_key="dummy-redirect-test", timeout=2
                ),
            )
        assert record.attempts[0].error == ModelErrorCode.REDIRECT
        assert len(observed) == 1
        assert observed[0][0] == "/v1/chat/completions"

    def test_cli_reads_only_selected_test_credential_and_saves_wire_response(self):
        with (
            patch.dict(
                "os.environ",
                {"DecisionGraph_TOOL_TEST_TOKEN": "fixture-key", "OPENAI_API_KEY": "unused"},
            ),
            server_with((200, envelope(reply(text="Loopback ready.")), {})) as (
                base,
                observed,
            ),
            tempfile.TemporaryDirectory() as temporary,
            redirect_stdout(io.StringIO()) as output,
        ):
            trace_file = Path(temporary) / "transcript.json"
            status = main([
                "tool-run",
                str(EPISODE),
                str(trace_file),
                "--base-url",
                base,
                "--api-key-env",
                "DecisionGraph_TOOL_TEST_TOKEN",
                "--timeout",
                "2",
            ])
            assert status == 0
            assert json.loads(output.getvalue())["stop_reason"] == "completed"
            saved = trace_file.read_text()
            assert "fixture-key" not in saved
            verify_tool_episode(
                self.episode, ToolTranscript.from_dict(json.loads(saved))
            )
        assert observed[0][1] == "Bearer fixture-key"

    def test_rejects_unexpected_json_and_oversize_declared_responses(self, subtests):
        for status, body, headers, expected in (
            (200, b'{"choices":[]}', {}, ModelErrorCode.INVALID_REPLY),
            (200, b"{}", {"Content-Type": "text/plain"}, ModelErrorCode.INVALID_REPLY),
            (
                200,
                b"",
                {"Content-Length": str(512 * 1024 + 1)},
                ModelErrorCode.BODY_LIMIT,
            ),
            (401, b"diagnostics remain private", {}, ModelErrorCode.HTTP),
        ):
            with (
                subtests.test(expected=expected),
                server_with((status, body, headers)) as (base, _),
            ):
                record = run_tool_episode(
                    self.episode, ChatCompletionsTransport(base, timeout=2)
                )
                assert record.attempts[0].error == expected
                assert "diagnostics remain private" not in json.dumps(record.to_dict())

    def test_rejects_ambient_or_ambiguous_auth_and_plain_non_loopback(self, subtests):
        for url in (
            "http://example.com/v1",
            "http://localhost/v1",
            "http://127.0.0.1:0/v1",
            "https://user:password@example.com/v1",
            "https://example.com/v1?query=1",
            "https://example.com/v1#fragment",
            "https://example.com/v1/chat/completions",
        ):
            with subtests.test(url=url), pytest.raises(FormatError):
                ChatCompletionsTransport(url)
        with pytest.raises(FormatError):
            ChatCompletionsTransport("http://127.0.0.1/v1", api_key="invalid token\n")
        with (
            patch.dict("os.environ", {"OPENAI_API_KEY": "unused-dummy-token"}),
            server_with((200, envelope(reply(text="No bearer needed.")), {})) as (
                base,
                observed,
            ),
        ):
            record = run_tool_episode(
                self.episode, ChatCompletionsTransport(base, timeout=2)
            )
        assert record.stop_reason == StopReason.COMPLETED
        assert observed[0][1] is None
