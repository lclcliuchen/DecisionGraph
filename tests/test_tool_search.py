import json
from copy import deepcopy
from operator import itemgetter
from pathlib import Path

import pytest

from decisiongraph import FormatError, ReplayMismatch, cli
from decisiongraph.tooling import ToolEpisode, verify_tool_episode
from decisiongraph.tooling.episode import run_tool_episode
from decisiongraph.tooling.search import (
    ToolSearchFixtures,
    ToolSearchSettings,
    search_tool_episode,
    verify_tool_search,
)
from decisiongraph.tooling.transport import FixtureTransport

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _example(suffix):
    return json.loads((EXAMPLES / f"catalog.{suffix}.json").read_text())


@pytest.fixture
def catalog():
    return tuple(
        _example(suffix)
        for suffix in ("tool-episode", "tool-search-fixtures", "tool-search")
    )


def _search(episode, fixture, settings):
    return search_tool_episode(
        ToolEpisode.from_dict(episode),
        ToolSearchFixtures.from_dict(fixture),
        ToolSearchSettings.from_dict(settings),
    )


def _final(identifier, score=0, content=None):
    return {
        "id": identifier,
        "score": score,
        "step": {
            "reply": {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content or identifier},
            }
        },
    }


def test_cli_search_publishes_only_reports_that_fit_the_replay_limit(
    tmp_path, monkeypatch, capsys
):
    fixtures = [
        EXAMPLES / f"catalog.{suffix}.json"
        for suffix in ("tool-episode", "tool-search-fixtures", "tool-search")
    ]
    report = tmp_path / "report.json"
    arguments = list(map(str, (*fixtures, report)))
    assert cli.main(["tool-search", *arguments]) == 0
    created = json.loads(capsys.readouterr().out)
    assert created["selected_path"] == ["verified", "quote", "answer"]
    assert cli.main(["replay-tool-search", *arguments]) == 0
    assert json.loads(capsys.readouterr().out) == created

    previous = report.read_bytes()
    input_limit = max(path.stat().st_size for path in fixtures)
    assert len(previous) > input_limit
    monkeypatch.setattr(cli, "_MAX_TOOL_DOCUMENT_BYTES", input_limit)
    assert cli.main(["tool-search", *arguments]) == 1
    assert "tool search report exceeds" in capsys.readouterr().err
    assert report.read_bytes() == previous


def test_beam_recovers_late_reward_against_independent_exhaustive_tree(catalog):
    episode, fixtures, settings = catalog
    # Exhaustively score both leaves from the declared initial score and
    # the calculator operands, without using search, transport, or tool logic.
    reference = {
        ("fast", "answer"): 8 + 12 * 5,
        ("verified", "quote", "answer"): 0 + 12 * 6,
    }
    optimal = max(reference, key=reference.__getitem__)
    actual = _search(episode, fixtures, settings)
    greedy = _search(episode, fixtures, {**settings, "beam_width": 1})
    assert actual.selected_path == optimal
    assert actual.selected_score == reference[optimal]
    assert actual.summary()["final_text"] == "The total is 72."
    assert greedy.selected_path == ("fast", "answer")
    assert greedy.selected_score == reference[greedy.selected_path]
    assert greedy.summary()["final_text"] == "The total is 60."
    assert greedy.rounds[0].pruned == (("verified",),)
    assert actual.rounds[0].retained == (("fast",), ("verified",))
    assert actual.summary()["expanded"] == 5
    assert actual.summary()["tool_calls"] == 3

    # The same request digests, tool call IDs and results survive running the
    # selected path as an ordinary episode with the preexisting ordered tape.
    parsed_episode = ToolEpisode.from_dict(episode)
    selected = run_tool_episode(
        parsed_episode, FixtureTransport.from_dict(_example("tool-fixture"))
    )
    assert actual.selected == selected
    verify_tool_episode(parsed_episode, actual.selected)


def test_tied_scores_follow_lexical_full_paths_not_fixture_order(catalog):
    episode, fixtures, settings = catalog
    fixtures["nodes"] = [
        {
            "path": [],
            "candidates": [_final("z", -1), _final("a", -1), _final("middle", -1)],
        }
    ]
    first = _search(episode, fixtures, settings)
    fixtures["nodes"][0]["candidates"].reverse()
    second = _search(episode, fixtures, settings)
    assert first.selected_path == ("a",)
    assert first.selected_score == -1
    assert first.to_dict() == second.to_dict()


def test_fixture_binding_mismatch_isolated_from_sibling(catalog):
    episode, fixtures, settings = catalog
    fixtures["nodes"][2]["candidates"][0]["step"]["request_sha256"] = "0" * 64
    result = _search(episode, fixtures, settings)
    failure = next(item for item in result.steps if item.path == ("verified", "quote"))
    assert failure.stop_reason == "model_error_budget"
    assert failure.attempt.error == "fixture_request_mismatch"
    assert not failure.attempt.tool_results
    assert result.selected_path == ("fast", "answer")
    assert result.summary()["tool_calls"] == 2
    verify_tool_episode(ToolEpisode.from_dict(episode), result.selected)


def test_retry_preserves_history_and_rejects_reused_call_ids(catalog):
    episode, fixtures, settings = catalog
    episode["limits"]["model_retries"] = 1
    verified = fixtures["nodes"][0]["candidates"][1]["step"]
    retry = {"id": "retry", "score": 0, "step": {"error": "transport_error"}}
    fixtures["nodes"][2]["candidates"] = [retry]
    fixtures["nodes"][3] = {
        "path": ["verified", "retry"],
        "candidates": [
            {"id": "repeat", "score": 100, "step": {"reply": verified["reply"]}},
            _final("recover", 90),
        ],
    }
    result = _search(episode, fixtures, {**settings, "max_expansions": 6})
    attempts = {item.path[-1]: item.attempt for item in result.steps}
    assert attempts["retry"].error == "transport_error"
    assert (
        attempts["retry"].request_fingerprint == attempts["repeat"].request_fingerprint
    )
    failed = next(item for item in result.steps if item.path[-1] == "repeat")
    assert failed.attempt.error == "invalid_response"
    assert failed.stop_reason == "model_error_budget"
    assert result.selected_path == ("verified", "retry", "recover")
    verify_tool_episode(ToolEpisode.from_dict(episode), result.selected)


def test_global_tool_budget_is_separate_from_branch_budget(catalog):
    episode, fixtures, settings = catalog
    limited = _search(episode, fixtures, {**settings, "max_tool_calls": 2})
    assert limited.selected_path == ("fast", "answer")
    assert limited.summary()["tool_calls"] == 2
    global_rejection = next(
        item for item in limited.steps if item.path == ("verified", "quote")
    )
    assert global_rejection.stop_reason == "search_tool_call_budget"
    assert not global_rejection.attempt.tool_results

    episode["limits"]["tool_calls"] = 1
    local = _search(episode, fixtures, settings)
    assert local.selected_path == limited.selected_path
    local_rejection = next(
        item for item in local.steps if item.path == ("verified", "quote")
    )
    assert local_rejection.stop_reason == "tool_call_budget"
    assert not local_rejection.attempt.tool_results


def test_expansion_cap_keeps_partial_trace_without_pretending_completion(catalog):
    episode, fixtures, settings = catalog
    result = _search(episode, fixtures, {**settings, "max_expansions": 1})
    assert result.stop_reason == "expansion_budget"
    assert result.summary()["expanded"] == 1
    assert result.summary()["tool_calls"] == 1
    assert result.selected is None
    assert result.rounds[0].closed[0].path == ()
    assert result.rounds[0].closed[0].reason == "expansion_budget"


def test_multicall_preflight_and_branch_local_tool_errors(catalog):
    episode, fixtures, settings = catalog
    episode["limits"]["tool_errors"] = 1
    broken = deepcopy(fixtures["nodes"][0]["candidates"][0])
    broken["id"] = "broken"
    calls = broken["step"]["reply"]["message"]["tool_calls"]
    calls.insert(
        0,
        {
            "id": "unknown",
            "type": "function",
            "function": {"name": "wrong-tool", "arguments": "{}"},
        },
    )
    fixtures["nodes"][0]["candidates"].append(broken)
    cap = {**settings, "max_expansions": 6, "max_tool_calls": 4}
    result = _search(episode, fixtures, cap)
    bad = result.steps[0]
    assert bad.path == ("broken",)
    assert bad.stop_reason == "tool_error_budget"
    assert [item.error for item in bad.attempt.tool_results] == ["unknown_tool"]
    assert result.selected_path == ("verified", "quote", "answer")
    assert result.summary()["tool_calls"] == 4

    blocked = _search(episode, fixtures, {**cap, "max_tool_calls": 1})
    assert blocked.steps[0].stop_reason == "search_tool_call_budget"
    assert not blocked.steps[0].attempt.tool_results
    assert blocked.selected_path == ("fast", "answer")
    assert blocked.summary()["tool_calls"] == 1


def test_invalid_scored_observation_drops_only_that_branch(catalog):
    episode, fixtures, settings = catalog
    episode["tools"][0]["entries"]["starter-kit"] = True
    result = _search(episode, fixtures, {**settings, "reward_tools": ["unit_price"]})
    assert result.selected_path == ("fast", "answer")
    invalid = next(item for item in result.steps if item.path == ("verified",))
    assert invalid.stop_reason == "invalid_score"
    assert invalid.score is None
    assert invalid.attempt.tool_results[0].value is True


def test_missing_fixture_and_oversized_request_are_explicit_closures(catalog):
    episode, fixtures, settings = catalog
    fixtures["nodes"] = fixtures["nodes"][:1]
    result = _search(episode, fixtures, settings)
    assert result.stop_reason == "no_completed_branch"
    assert [(closed.path, closed.reason) for closed in result.rounds[-1].closed] == [
        (("fast",), "missing_fixture"),
        (("verified",), "missing_fixture"),
    ]
    episode["messages"] = [{"role": "user", "content": "x" + "\x01" * 16000}] * 8
    too_large = _search(episode, fixtures, settings)
    assert not too_large.steps
    assert too_large.rounds[0].closed[0].reason == "request_limit"


def test_exact_replay_rejects_altered_speculative_and_selected_evidence(catalog):
    episode, fixtures, settings = catalog
    episode = ToolEpisode.from_dict(episode)
    fixtures = ToolSearchFixtures.from_dict(fixtures)
    settings = ToolSearchSettings.from_dict(settings)
    document = search_tool_episode(episode, fixtures, settings).to_dict()
    assert (
        verify_tool_search(episode, fixtures, settings, document).to_dict() == document
    )

    corrupted = deepcopy(document)
    corrupted["steps"][0]["attempt"]["tool_results"][0]["value"] = 72
    with pytest.raises(ReplayMismatch, match="differs from deterministic replay"):
        verify_tool_search(episode, fixtures, settings, corrupted)
    corrupted = deepcopy(document)
    corrupted["selected_path"] = ["fast"]
    with pytest.raises(ReplayMismatch, match="differs from deterministic replay"):
        verify_tool_search(episode, fixtures, settings, corrupted)
    corrupted = deepcopy(document)
    corrupted["steps"][0]["score"] = float("nan")
    with pytest.raises(ReplayMismatch, match="not a finite JSON"):
        verify_tool_search(episode, fixtures, settings, corrupted)


@pytest.mark.parametrize(
    ("override", "reason"),
    [
        ({"beam_width": 0}, "beam_width"),
        ({"max_expansions": True}, "max_expansions"),
        ({"max_tool_calls": -1}, "max_tool_calls"),
        ({"reward_tools": ["multiply", "multiply"]}, "must be unique"),
        ({"reward_tools": ["unregistered"]}, "must be declared"),
    ],
)
def test_invalid_search_settings(catalog, override, reason):
    episode, fixtures, settings = catalog
    with pytest.raises(FormatError, match=reason):
        _search(episode, fixtures, {**settings, **override})


@pytest.mark.parametrize("failure", ["orphan", "duplicate", "nonfinite"])
def test_invalid_fixture_tree(catalog, failure):
    _, fixtures, _ = catalog
    match failure:
        case "orphan":
            fixtures["nodes"][3]["path"][-1] = "unregistered"
            message = "no matching parent"
        case "duplicate":
            fixtures["nodes"][0]["candidates"] *= 2
            message = "must be unique"
        case _:
            fixtures["nodes"][0]["candidates"][0]["score"] = float("inf")
            message = "finite JSON"
    with pytest.raises(FormatError, match=message):
        ToolSearchFixtures.from_dict(fixtures)


@pytest.fixture
def bounded_catalog():
    return tuple(
        _example(suffix)
        for suffix in (
            "tool-episode",
            "tool-bounded-search-fixtures",
            "tool-bounded-search",
        )
    )


def test_bounded_search_proves_late_winner_against_exhaustive_fixture(bounded_catalog):
    episode, fixtures, settings = bounded_catalog
    # Enumerate the declared independent quote leaves and score increments.
    leaves = [
        (("fast", "answer"), 8, 60),
        (("verified", "quote", "answer"), 12, 72),
        (("low", "answer"), 1, 48),
        (("range", "answer"), 4, 36),
        (("fallback",), 3, None),
    ]
    target = max(leaves, key=itemgetter(1))
    complete = _search(episode, fixtures, settings)
    greedy = _search(
        episode,
        fixtures,
        {
            "schema": "decisiongraph.tool-search.v2",
            "beam_width": 1,
            "max_expansions": settings["max_expansions"],
            "max_tool_calls": settings["max_tool_calls"],
        },
    )
    assert complete.selected_path == target[0]
    assert complete.selected_score == target[1]
    assert complete.summary()["final_text"] == f"The total is {target[2]}."
    assert complete.summary()["expanded"] == 3
    assert complete.summary()["tool_calls"] == 2
    assert complete.certificate.status == "optimal"
    assert complete.certificate.upper_bound == target[1]
    assert complete.certificate.gap == 0
    assert not complete.certificate.open
    assert {
        branch.path: branch.upper_bound for branch in complete.certificate.pruned
    } == {path[:1]: score for path, score, _ in leaves if path != target[0]}
    assert greedy.certificate is None
    assert greedy.selected_path == ("fast", "answer")
    assert greedy.summary()["expanded"] == 6
    assert greedy.summary()["final_text"] == "The total is 60."
    verify_tool_episode(ToolEpisode.from_dict(episode), complete.selected)


def test_global_cost_keeps_feasible_incumbent_and_an_upper_bound(bounded_catalog):
    episode, fixtures, _ = bounded_catalog
    result = _search(episode, fixtures, _example("tool-bounded-cost"))
    assert result.stop_reason == "search_tool_call_budget"
    assert result.selected_path == ("fallback",)
    assert result.selected_score == 3
    assert result.summary()["tool_calls"] == 1
    assert result.summary()["expanded"] == 5
    assert result.certificate.status == "bounded"
    assert result.certificate.upper_bound == 12
    assert result.certificate.gap == 9
    open_paths = {item.path: item.upper_bound for item in result.certificate.open}
    assert open_paths == {("fast",): 8, ("verified", "quote"): 12, ("range",): 4}


def test_expansion_budget_and_lexical_ties_are_distinct_from_score_gap(bounded_catalog):
    episode, fixtures, settings = bounded_catalog
    fixtures["nodes"] = [{"path": [], "candidates": [_final("z", 7), _final("a", 7)]}]
    limited = _search(episode, fixtures, {**settings, "max_expansions": 1})
    assert limited.selected_path == ("a",)
    assert limited.certificate.status == "bounded"
    assert limited.certificate.gap == 0
    assert limited.certificate.open[0].path == ("z",)
    assert limited.certificate.open[0].reason == "expansion_budget"
    proved = _search(episode, fixtures, settings)
    assert proved.selected_path == ("a",)
    assert proved.summary()["expanded"] == 2
    assert proved.certificate.status == "optimal"
    assert not proved.certificate.pruned


@pytest.mark.parametrize("damage", ["missing", "binding"])
def test_invalid_or_incomplete_fixture_cannot_prove_optimality(bounded_catalog, damage):
    episode, fixtures, settings = bounded_catalog
    root = fixtures["nodes"][0]
    good = next(item for item in root["candidates"] if item["id"] == "verified")
    fallback = next(item for item in root["candidates"] if item["id"] == "fallback")
    root["candidates"] = [good, fallback]
    if damage == "missing":
        fixtures["nodes"] = [root]
        expected = "missing_fixture"
    else:
        fixtures["nodes"] = [root, *fixtures["nodes"][2:4]]
        good["step"]["request_sha256"] = "0" * 64
        expected = "invalid_fixture_or_score"
    report = _search(episode, fixtures, settings)
    assert report.selected_path == ("fallback",)
    assert report.certificate.status == "unproved"
    assert report.certificate.upper_bound is None
    assert report.certificate.gap is None
    assert len(report.certificate.open) == 1
    assert report.certificate.open[0].path == ("verified",)
    assert report.certificate.open[0].reason == expected


def test_pure_lookup_reward_is_bounded_without_executing_unvisited_tools(
    bounded_catalog, monkeypatch
):
    from decisiongraph.tooling.tools import ToolSpec

    episode, fixtures, settings = bounded_catalog
    episode["tools"][0]["entries"]["unused-high-value"] = 50
    captured = _example("tool-fixture")["steps"][0]
    root_lookup = {"id": "lookup", "score": -3, "step": captured}
    fixtures["nodes"] = [
        {"path": [], "candidates": [_final("fallback", 4), root_lookup]},
        {"path": ["lookup"], "candidates": [_final("quote", 1)]},
    ]
    execution = []
    previous = ToolSpec.execute

    def observed(self, call):
        execution.append(call.id)
        return previous(self, call)

    monkeypatch.setattr(ToolSpec, "execute", observed)
    result = _search(episode, fixtures, {**settings, "reward_tools": ["unit_price"]})
    assert result.certificate.status == "optimal"
    assert result.selected_path == ("lookup", "quote")
    assert result.certificate.upper_bound == result.selected_score == 10
    assert result.steps[0].tool_reward == 12
    assert execution == ["call-price"]

    with pytest.raises(FormatError, match="rewards require lookup tools"):
        _search(episode, fixtures, {**settings, "reward_tools": ["multiply"]})
    root_lookup["score"] = 0.5
    with pytest.raises(FormatError, match="must be an integer"):
        _search(episode, fixtures, settings)


def test_proof_distinguishes_structural_infeasibility_from_unsearched_paths(
    bounded_catalog,
):
    episode, fixtures, settings = bounded_catalog
    episode["limits"]["model_turns"] = 1
    root = fixtures["nodes"][0]
    category = next(item for item in root["candidates"] if item["id"] == "fast")
    fixtures["nodes"] = [{"path": [], "candidates": [category]}]
    report = _search(episode, fixtures, settings)
    assert report.selected is None
    assert report.certificate.status == "infeasible"
    assert report.certificate.upper_bound is None
    assert report.certificate.open == ()
    assert report.steps[0].stop_reason == "model_turn_budget"


def test_bounded_report_replay_rejects_forged_optimality(bounded_catalog):
    episode, fixtures, settings = bounded_catalog
    episode = ToolEpisode.from_dict(episode)
    fixtures = ToolSearchFixtures.from_dict(fixtures)
    settings = ToolSearchSettings.from_dict(settings)
    report = search_tool_episode(episode, fixtures, settings)
    document = report.to_dict()
    assert document["schema"] == "decisiongraph.tool-search-report.v3"
    assert verify_tool_search(episode, fixtures, settings, document) == report
    altered = deepcopy(document)
    altered["certificate"]["pruned"][0]["upper_bound"] += 1
    with pytest.raises(ReplayMismatch, match="deterministic replay"):
        verify_tool_search(episode, fixtures, settings, altered)


def test_bounded_cli_search_and_replay(tmp_path, capsys):
    paths = [
        str(EXAMPLES / f"catalog.{suffix}.json")
        for suffix in (
            "tool-episode",
            "tool-bounded-search-fixtures",
            "tool-bounded-search",
        )
    ]
    report = tmp_path / "bounded.json"
    assert cli.main(["tool-search", *paths, str(report)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["certificate_status"] == "optimal"
    assert summary["score_upper_bound"] == 12
    assert cli.main(["replay-tool-search", *paths, str(report)]) == 0
    assert json.loads(capsys.readouterr().out) == summary
