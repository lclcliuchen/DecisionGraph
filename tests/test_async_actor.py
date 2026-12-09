import asyncio
from threading import Event

import pytest

from decisiongraph import EvaluationError, FormatError

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None

if torch is not None:
    from decisiongraph.neural import (
        ActorSpec,
        ActorWorkerClosedError,
        AsyncNeuralActor,
        NeuralActor,
    )
    from decisiongraph.neural import async_actor as worker_module


def declaration():
    return ActorSpec.from_dict({
        "schema": "decisiongraph.neural-actor.v2",
        "features": [
            {"name": "load", "type": "number", "center": 2},
            {"name": "ready", "type": "boolean"},
            {"name": "region", "type": "label", "values": ["east", "west"]},
        ],
        "actions": ["allocate", "defer", "migrate"],
        "hidden": [8, 4],
    })


def state(index):
    return {
        "load": index + 0.5,
        "ready": index % 3 == 0,
        "region": "west" if index % 2 else "east",
    }


def features(spec, index):
    return torch.tensor(spec.encode(state(index)), dtype=torch.float64)


def serial(actor, row):
    with torch.no_grad():
        return actor(row.unsqueeze(0))[0]


async def wait_pending(worker, count):
    await asyncio.sleep(0)
    assert worker.stats().pending == count


def block_first_forward(monkeypatch):
    entered = asyncio.Event()
    release = Event()
    loop = asyncio.get_running_loop()
    infer = worker_module._infer

    def gated(actor, rows):
        loop.call_soon_threadsafe(entered.set)
        if not release.wait(3):
            raise RuntimeError("test did not release the CPU lane")
        return infer(actor, rows)

    monkeypatch.setattr(worker_module, "_infer", gated)
    return entered, release


@pytest.mark.skipif(torch is None, reason="optional PyTorch backend is not installed")
class TestAsyncActor:
    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def single_torch_thread(cls):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        yield
        torch.set_num_threads(previous)

    def test_mixed_inputs_match_distinct_serial_rows_and_frozen_actor(self):
        actor = NeuralActor(declaration(), seed=17)
        encoded = [features(actor.spec, index) for index in range(10)]
        expected = [serial(actor, row) for row in encoded]
        worker = AsyncNeuralActor(actor, max_batch_size=4, max_pending=10)
        fingerprint = actor.fingerprint
        with torch.no_grad():
            actor.biases[-1].add_(10)

        async def exercise():
            async with worker:
                rows = await asyncio.gather(*[
                    worker.predict(state(index))
                    if index % 2
                    else worker.predict_encoded(row)
                    for index, row in enumerate(encoded)
                ])
                await worker.drain()
            assert worker.spec.actions == ("allocate", "defer", "migrate")
            assert worker.actor_fingerprint == fingerprint != actor.fingerprint
            assert len({tuple(row.tolist()) for row in rows}) == len(rows)
            for actual, reference in zip(rows, expected, strict=True):
                assert actual.device.type == "cpu"
                assert actual.dtype == torch.float64
                assert not actual.requires_grad
                torch.testing.assert_close(actual, reference, rtol=0, atol=1e-14)
            assert len({row.untyped_storage().data_ptr() for row in rows}) == len(rows)
            stats = worker.stats()
            assert stats.batch_sizes == ((2, 1), (4, 2))
            assert (stats.accepted, stats.completed, stats.model_calls) == (10, 10, 3)
            assert stats.peak_pending == 10
            assert stats.pending == 0
            with pytest.raises(ActorWorkerClosedError):
                await worker.predict(state(0))

        asyncio.run(exercise())

    def test_fixed_window_waits_for_a_second_request_and_default_uses_no_timer(
        self, monkeypatch
    ):
        async def exercise():
            timer_started = asyncio.Event()
            timeout_at = asyncio.timeout_at

            def record_timer(deadline):
                timer_started.set()
                return timeout_at(deadline)

            monkeypatch.setattr(asyncio, "timeout_at", record_timer)
            actor = NeuralActor(declaration(), seed=17)
            async with AsyncNeuralActor(actor, max_batch_size=2) as opportunistic:
                await opportunistic.predict(state(0))
                await asyncio.gather(*[
                    opportunistic.predict(state(index)) for index in (1, 2)
                ])
                assert opportunistic.stats().batch_sizes == ((1, 1), (2, 1))
                assert not timer_started.is_set()
            async with AsyncNeuralActor(
                actor,
                max_batch_size=2,
                max_wait_seconds=1,
            ) as fixed:
                first = asyncio.create_task(fixed.predict(state(3)))
                await asyncio.wait_for(timer_started.wait(), 1)
                assert not first.done()
                second = asyncio.create_task(fixed.predict(state(4)))
                for index, row in zip(
                    (3, 4), await asyncio.gather(first, second), strict=True
                ):
                    torch.testing.assert_close(
                        row, serial(actor, features(actor.spec, index))
                    )
                assert fixed.stats().batch_sizes == ((2, 1),)

        asyncio.run(exercise())

    def test_opportunistic_batches_requests_admitted_during_a_forward(
        self, monkeypatch
    ):
        async def exercise():
            entered, release = block_first_forward(monkeypatch)
            actor = NeuralActor(declaration(), seed=17)
            async with AsyncNeuralActor(
                actor, max_batch_size=4, max_pending=5
            ) as worker:
                first = asyncio.create_task(worker.predict(state(0)))
                try:
                    await asyncio.wait_for(entered.wait(), 1)
                    pending = [
                        asyncio.create_task(worker.predict(state(index)))
                        for index in range(1, 5)
                    ]
                    await wait_pending(worker, 5)
                    pending[1].cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await pending[1]
                    assert worker.stats().pending == 4
                finally:
                    release.set()
                rows = await asyncio.gather(first, pending[0], pending[2], pending[3])
                for index, row in zip((0, 1, 3, 4), rows, strict=True):
                    torch.testing.assert_close(
                        row, serial(actor, features(actor.spec, index))
                    )
                stats = worker.stats()
                assert stats.batch_sizes == ((1, 1), (3, 1))
                assert stats.peak_pending == 5
                assert stats.cancelled == 1
                assert stats.pending == 0

        asyncio.run(exercise())

    def test_admission_backpressure_queued_and_active_cancellation(self, monkeypatch):
        async def exercise():
            entered, release = block_first_forward(monkeypatch)
            actor = NeuralActor(declaration(), seed=17)
            async with AsyncNeuralActor(
                actor, max_batch_size=1, max_pending=2
            ) as worker:
                active = asyncio.create_task(worker.predict(state(0)))
                drain = None
                try:
                    await asyncio.wait_for(entered.wait(), 1)
                    queued = asyncio.create_task(worker.predict(state(1)))
                    await wait_pending(worker, 2)
                    with pytest.raises(TimeoutError):
                        await worker.predict(state(2), timeout=0.01)
                    assert worker.stats().accepted == worker.stats().peak_pending == 2
                    waiting = asyncio.create_task(worker.predict(state(3), timeout=1))
                    await asyncio.sleep(0)
                    assert worker.stats().accepted == 2
                    queued.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await queued
                    await wait_pending(worker, 2)
                    assert worker.stats().accepted == 3
                    active.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await active
                    assert worker.stats().pending == 2
                    drain = asyncio.create_task(worker.drain())
                    await asyncio.sleep(0)
                    assert not drain.done()
                finally:
                    release.set()
                await asyncio.wait_for(drain, 1)
                actual = await waiting
                torch.testing.assert_close(
                    actual, serial(actor, features(actor.spec, 3))
                )
                stats = worker.stats()
                assert (stats.timed_out, stats.cancelled, stats.completed) == (1, 2, 1)
                assert (stats.accepted, stats.pending, stats.model_calls) == (3, 0, 2)

        asyncio.run(exercise())

    def test_short_deadline_flushes_partial_batch(self):
        actor = NeuralActor(declaration(), seed=17)

        async def exercise():
            async with AsyncNeuralActor(
                actor,
                max_batch_size=4,
                max_wait_seconds=1,
            ) as worker:
                actual = await worker.predict(state(2), timeout=0.25)
                torch.testing.assert_close(
                    actual, serial(actor, features(actor.spec, 2))
                )
                assert worker.stats().batch_sizes == ((1, 1),)

        asyncio.run(exercise())

    def test_active_timeout_preserves_capacity_until_native_completion(
        self, monkeypatch
    ):
        async def exercise():
            entered, release = block_first_forward(monkeypatch)
            actor = NeuralActor(declaration(), seed=17)
            async with AsyncNeuralActor(
                actor, max_batch_size=1, max_pending=1
            ) as worker:
                request = asyncio.create_task(worker.predict(state(0), timeout=0.06))
                try:
                    await asyncio.wait_for(entered.wait(), 1)
                    with pytest.raises(TimeoutError):
                        await request
                    assert worker.stats().pending == 1
                    with pytest.raises(TimeoutError):
                        await worker.predict(state(1), timeout=0)
                finally:
                    release.set()
                await asyncio.wait_for(worker.drain(), 1)
                assert worker.stats().accepted == 1
                assert worker.stats().timed_out == 2
                assert worker.stats().completed == 0
                assert worker.stats().model_calls == 1

        asyncio.run(exercise())

    def test_admitted_only_drain_finishes_before_later_native_rows(self, monkeypatch):
        async def exercise():
            actor = NeuralActor(declaration(), seed=17)
            matrix = torch.stack([features(actor.spec, index) for index in range(4)])
            loop = asyncio.get_running_loop()
            entered = [asyncio.Event() for _ in range(3)]
            release = [Event() for _ in range(3)]
            native_sizes = []
            infer = worker_module._infer

            def gated(actor, rows):
                index = len(native_sizes)
                native_sizes.append(len(rows))
                loop.call_soon_threadsafe(entered[index].set)
                if not release[index].wait(3):
                    raise RuntimeError("test did not release this forward")
                return infer(actor, rows)

            monkeypatch.setattr(worker_module, "_infer", gated)
            async with AsyncNeuralActor(
                actor, max_batch_size=2, max_pending=5
            ) as worker:
                group = asyncio.create_task(worker.predict_encoded_batch(matrix))
                try:
                    await asyncio.wait_for(entered[0].wait(), 1)
                    prefix = asyncio.create_task(worker.drain(admitted_only=True))
                    abandoned = asyncio.create_task(worker.drain(admitted_only=True))
                    await asyncio.sleep(0)
                    abandoned.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await abandoned
                    later = asyncio.create_task(worker.predict(state(4)))
                    await wait_pending(worker, 5)
                    full = asyncio.create_task(worker.drain())
                    extended = asyncio.create_task(worker.drain(admitted_only=True))
                    await asyncio.sleep(0)

                    release[0].set()
                    await asyncio.wait_for(entered[1].wait(), 1)
                    assert not group.done()
                    assert not prefix.done()
                    release[1].set()
                    await asyncio.wait_for(entered[2].wait(), 1)
                    await asyncio.wait_for(prefix, 1)
                    assert [task.done() for task in (later, extended, full)] == [
                        False,
                        False,
                        False,
                    ]
                    for index, row in enumerate(await group):
                        torch.testing.assert_close(row, serial(actor, matrix[index]))
                finally:
                    for event in release:
                        event.set()
                await later
                await asyncio.wait_for(asyncio.gather(extended, full), 1)
                assert native_sizes == [2, 2, 1]
                assert worker.stats().completed == 5
                assert worker.stats().pending == 0
                assert not worker._drain_waiters

        asyncio.run(exercise())

    def test_admitted_only_drain_waits_for_active_rows_after_abort(self, monkeypatch):
        async def exercise():
            entered, release = block_first_forward(monkeypatch)
            actor = NeuralActor(declaration(), seed=17)
            matrix = torch.stack([features(actor.spec, index) for index in range(4)])
            async with AsyncNeuralActor(
                actor, max_batch_size=2, max_pending=4
            ) as worker:
                group = asyncio.create_task(worker.predict_encoded_batch(matrix))
                try:
                    await asyncio.wait_for(entered.wait(), 1)
                    prefix = asyncio.create_task(worker.drain(admitted_only=True))
                    await asyncio.sleep(0)
                    close = asyncio.create_task(worker.close(drain=False))
                    with pytest.raises(ActorWorkerClosedError):
                        await asyncio.wait_for(group, 1)
                    assert worker.stats().pending == 2
                    assert not prefix.done()
                    assert not close.done()
                finally:
                    release.set()
                await asyncio.wait_for(asyncio.gather(prefix, close), 1)
                assert worker.stats().accepted == worker.stats().failed == 4
                assert worker.stats().pending == 0
                assert not worker._drain_waiters

        asyncio.run(exercise())

    def test_graceful_close_flushes_tail_and_snapshots_encoded_input(self):
        actor = NeuralActor(declaration(), seed=17)
        encoded = features(actor.spec, 5).requires_grad_()
        expected = serial(actor, encoded)

        async def exercise():
            worker = AsyncNeuralActor(actor, max_batch_size=4, max_wait_seconds=1)
            request = asyncio.create_task(worker.predict_encoded(encoded))
            await wait_pending(worker, 1)
            with torch.no_grad():
                encoded.zero_()
            await asyncio.wait_for(worker.close(), 0.75)
            torch.testing.assert_close(await request, expected)
            assert worker.stats().batch_sizes == ((1, 1),)
            assert worker.stats().completed == 1
            await worker.close()

        asyncio.run(exercise())

    def test_abort_fails_waiters_and_shielded_close_joins_lane(self, monkeypatch):
        async def exercise():
            entered, release = block_first_forward(monkeypatch)
            actor = NeuralActor(declaration(), seed=17)
            worker = AsyncNeuralActor(actor, max_batch_size=1, max_pending=2)
            active = asyncio.create_task(worker.predict(state(0)))
            try:
                await asyncio.wait_for(entered.wait(), 1)
                queued = asyncio.create_task(worker.predict(state(1)))
                await wait_pending(worker, 2)
                waiting = asyncio.create_task(worker.predict(state(2)))
                closing = asyncio.create_task(worker.close(drain=False))
                results = await asyncio.wait_for(
                    asyncio.gather(active, queued, waiting, return_exceptions=True),
                    1,
                )
                assert all(
                    isinstance(error, ActorWorkerClosedError) for error in results
                )
                assert not closing.done()
                assert worker.stats().pending == 1
                closing.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await closing
                assert worker.stats().pending == 1
            finally:
                release.set()
                await asyncio.wait_for(worker.close(), 1)
            stats = worker.stats()
            assert (stats.accepted, stats.failed, stats.pending) == (2, 2, 0)
            assert stats.model_calls == 1

        asyncio.run(exercise())

    def test_error_isolation_handles_raised_and_nonfinite_rows(self):
        class InvalidForTwoStates(NeuralActor):
            def forward(self, inputs):
                coordinates = inputs[:, 0]
                if (coordinates == 0.5).any():
                    raise ValueError("unsupported state in test actor")
                logits = super().forward(inputs)
                return logits.masked_fill(
                    (coordinates == 1.5).unsqueeze(1), float("nan")
                )

        actor = InvalidForTwoStates(declaration(), seed=17)

        async def exercise():
            async with AsyncNeuralActor(actor, max_batch_size=4) as worker:
                good, next_good, raised, invalid = await asyncio.gather(
                    *[worker.predict(state(index)) for index in range(4)],
                    return_exceptions=True,
                )
                torch.testing.assert_close(good, serial(actor, features(actor.spec, 0)))
                torch.testing.assert_close(
                    next_good, serial(actor, features(actor.spec, 1))
                )
                assert isinstance(raised, EvaluationError)
                assert isinstance(raised.__cause__, ValueError)
                assert isinstance(invalid, EvaluationError)
                assert "not finite" in str(invalid)
                assert worker.stats().batch_sizes == ((4, 1),)
                assert worker.stats().model_calls == 5
                actual = await worker.predict(state(9))
                torch.testing.assert_close(
                    actual, serial(actor, features(actor.spec, 9))
                )
                assert worker.stats().failed == 2

        asyncio.run(exercise())

    def test_validates_cpu_float64_inputs_and_bounds(self):
        actor = NeuralActor(declaration(), seed=17)

        async def exercise():
            async with AsyncNeuralActor(actor) as worker:
                row = features(actor.spec, 0)
                for invalid in (row.float(), row.unsqueeze(0), row.to_sparse()):
                    with pytest.raises(FormatError, match="dense CPU float64"):
                        await worker.predict_encoded(invalid)
                row[0] = float("inf")
                with pytest.raises(FormatError, match="finite"):
                    await worker.predict_encoded(row)
                with pytest.raises(FormatError, match="missing feature"):
                    await worker.predict({})
                with pytest.raises(FormatError, match="timeout"):
                    await worker.predict(state(0), timeout=-1)
                assert worker.stats().accepted == 0

        asyncio.run(exercise())
        with pytest.raises(FormatError, match="pending limit"):
            AsyncNeuralActor(actor, max_batch_size=2, max_pending=1)
        with pytest.raises(FormatError, match="must use CPU float64"):
            AsyncNeuralActor(actor.float())

    @pytest.mark.parametrize("width", [32, 33])
    def test_encoded_finite_checks_preserve_strided_rows(self, width):
        actor = NeuralActor(
            ActorSpec.from_dict({
                "schema": "decisiongraph.neural-actor.v2",
                "features": [
                    {
                        "name": "region",
                        "type": "label",
                        "values": [f"region-{index}" for index in range(width)],
                    }
                ],
                "actions": ["allocate", "defer"],
                "hidden": [4],
            }),
            seed=17,
        )
        row = torch.arange(width * 2, dtype=torch.float64)[::2]
        assert not row.is_contiguous()

        async def exercise():
            async with AsyncNeuralActor(actor) as worker:
                torch.testing.assert_close(
                    await worker.predict_encoded(row), serial(actor, row)
                )
                row[-1] = float("nan")
                with pytest.raises(FormatError, match="finite"):
                    await worker.predict_encoded(row)
                assert worker.stats().accepted == 1

        asyncio.run(exercise())

    def test_encoded_matrix_preserves_order_capacity_and_output_storage(
        self, monkeypatch
    ):
        actor = NeuralActor(declaration(), seed=17)
        matrix = torch.stack([features(actor.spec, index) for index in range(10)])
        matrix = matrix.T.contiguous().T.requires_grad_()
        assert not matrix.is_contiguous()
        expected = tuple(serial(actor, row) for row in matrix)

        async def exercise():
            entered, release = block_first_forward(monkeypatch)
            async with AsyncNeuralActor(
                actor, max_batch_size=4, max_pending=10
            ) as worker:
                prediction = asyncio.create_task(
                    worker.predict_encoded_batch(matrix, timeout=1)
                )
                try:
                    await asyncio.wait_for(entered.wait(), 1)
                    with torch.no_grad():
                        matrix.zero_()
                finally:
                    release.set()
                rows = await prediction
                for row, reference in zip(rows, expected, strict=True):
                    torch.testing.assert_close(row, reference, rtol=0, atol=1e-14)
                    assert row.dtype == torch.float64
                    assert row.device.type == "cpu"
                    assert not row.requires_grad
                assert len({row.untyped_storage().data_ptr() for row in rows}) == 10
                rows[0].zero_()
                torch.testing.assert_close(rows[1], expected[1])
                stats = worker.stats()
                assert stats.batch_sizes == ((2, 1), (4, 2))
                assert (
                    stats.accepted,
                    stats.completed,
                    stats.peak_pending,
                    stats.pending,
                ) == (10, 10, 10, 0)

        asyncio.run(exercise())

    def test_encoded_matrix_wait_is_atomic_and_cancelled_rows_release_only_queue(
        self, monkeypatch
    ):
        async def exercise():
            entered, release = block_first_forward(monkeypatch)
            actor = NeuralActor(declaration(), seed=17)
            matrix = torch.stack([features(actor.spec, index) for index in range(1, 4)])
            async with AsyncNeuralActor(
                actor, max_batch_size=1, max_pending=3
            ) as worker:
                active = asyncio.create_task(worker.predict(state(0)))
                try:
                    await asyncio.wait_for(entered.wait(), 1)
                    with pytest.raises(TimeoutError):
                        await worker.predict_encoded_batch(matrix, timeout=0.01)
                    assert worker.stats().pending == 1
                    assert worker.stats().accepted == 1
                    queued = asyncio.create_task(
                        worker.predict_encoded_batch(matrix[:2])
                    )
                    await wait_pending(worker, 3)
                    queued.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await queued
                    assert worker.stats().pending == 1
                finally:
                    release.set()
                await active
                await worker.drain()
                stats = worker.stats()
                assert (stats.timed_out, stats.cancelled, stats.completed) == (3, 2, 1)
                assert (stats.accepted, stats.model_calls, stats.pending) == (3, 1, 0)

        asyncio.run(exercise())

    def test_encoded_matrix_timeout_keeps_native_rows_counted(self, monkeypatch):
        async def exercise():
            entered, release = block_first_forward(monkeypatch)
            actor = NeuralActor(declaration(), seed=17)
            matrix = torch.stack([features(actor.spec, index) for index in range(3)])
            async with AsyncNeuralActor(
                actor, max_batch_size=2, max_pending=3
            ) as worker:
                pending = asyncio.create_task(
                    worker.predict_encoded_batch(matrix, timeout=0.08)
                )
                try:
                    await asyncio.wait_for(entered.wait(), 1)
                    with pytest.raises(TimeoutError):
                        await pending
                    assert worker.stats().pending == 2
                finally:
                    release.set()
                await worker.drain()
                stats = worker.stats()
                assert (stats.accepted, stats.timed_out, stats.completed) == (3, 3, 0)
                assert stats.batch_sizes == ((2, 1),)
                assert (stats.pending, stats.model_calls) == (0, 1)

        asyncio.run(exercise())

    def test_waiting_atomic_matrix_is_admitted_before_later_singles(self, monkeypatch):
        async def exercise():
            entered, release = block_first_forward(monkeypatch)
            infer = worker_module._infer
            native_order = []

            def recorded(actor, rows):
                native_order.extend(float(row[0]) for row in rows)
                return infer(actor, rows)

            monkeypatch.setattr(worker_module, "_infer", recorded)
            actor = NeuralActor(declaration(), seed=17)
            rows = [features(actor.spec, index) for index in range(6)]
            async with AsyncNeuralActor(
                actor, max_batch_size=1, max_pending=3
            ) as worker:
                active = asyncio.create_task(worker.predict_encoded(rows[0]))
                try:
                    await asyncio.wait_for(entered.wait(), 1)
                    matrix = asyncio.create_task(
                        worker.predict_encoded_batch(torch.stack(rows[1:4]))
                    )
                    await asyncio.sleep(0)
                    later = [
                        asyncio.create_task(worker.predict_encoded(row))
                        for row in rows[4:]
                    ]
                    await asyncio.sleep(0)
                    blocked = worker.stats()
                finally:
                    release.set()
                result = (
                    await active,
                    *(await matrix),
                    *(await asyncio.gather(*later)),
                )
                assert blocked.pending == blocked.accepted == 1
                assert native_order == [float(row[0]) for row in rows]
                for logits, row in zip(result, rows, strict=True):
                    torch.testing.assert_close(logits, serial(actor, row))
                counters = worker.stats()
                assert counters.completed == counters.accepted == 6
                assert counters.peak_pending == 3
                assert counters.pending == 0

        asyncio.run(exercise())

    @pytest.mark.parametrize("expiry", ["cancel", "deadline"])
    def test_head_capacity_waiter_releases_turn_on_interruption(
        self, monkeypatch, expiry
    ):
        async def exercise():
            entered, release = block_first_forward(monkeypatch)
            actor = NeuralActor(declaration(), seed=17)
            matrix = torch.stack([features(actor.spec, index) for index in range(1, 4)])
            async with AsyncNeuralActor(
                actor, max_batch_size=1, max_pending=3
            ) as worker:
                held = asyncio.create_task(worker.predict(state(0)))
                try:
                    await asyncio.wait_for(entered.wait(), 1)
                    head = asyncio.create_task(
                        worker.predict_encoded_batch(
                            matrix, timeout=0.08 if expiry == "deadline" else None
                        )
                    )
                    await asyncio.sleep(0)
                    follower = asyncio.create_task(worker.predict(state(4)))
                    await wait_pending(worker, 1)
                    if expiry == "cancel":
                        head.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await head
                    else:
                        with pytest.raises(TimeoutError):
                            await head
                    await wait_pending(worker, 2)
                    assert worker.stats().accepted == 2
                    assert not held.done()
                    assert not follower.done()
                finally:
                    release.set()
                logged = await follower
                torch.testing.assert_close(
                    logged, serial(actor, features(actor.spec, 4))
                )
                await held
                counters = worker.stats()
                assert counters.timed_out == (3 if expiry == "deadline" else 0)
                assert counters.cancelled == (3 if expiry == "cancel" else 0)
                assert counters.completed == counters.accepted == 2
                assert counters.pending == 0

        asyncio.run(exercise())

    def test_close_rejects_capacity_waiters_and_joins_the_active_forward(
        self, monkeypatch
    ):
        async def exercise():
            entered, release = block_first_forward(monkeypatch)
            actor = NeuralActor(declaration(), seed=17)
            matrix = torch.stack([features(actor.spec, index) for index in range(1, 4)])
            async with AsyncNeuralActor(
                actor, max_batch_size=1, max_pending=3
            ) as worker:
                held = asyncio.create_task(worker.predict(state(0)))
                try:
                    await asyncio.wait_for(entered.wait(), 1)
                    head = asyncio.create_task(worker.predict_encoded_batch(matrix))
                    await asyncio.sleep(0)
                    follower = asyncio.create_task(worker.predict(state(4)))
                    await wait_pending(worker, 1)
                    close = asyncio.create_task(worker.close(drain=False))
                    for waiter in (head, follower, held):
                        with pytest.raises(ActorWorkerClosedError):
                            await asyncio.wait_for(waiter, 1)
                    assert not close.done()
                    assert worker.stats().pending == 1
                finally:
                    release.set()
                await asyncio.wait_for(close, 1)
                assert worker.stats().accepted == worker.stats().failed == 1
                assert worker.stats().pending == 0

        asyncio.run(exercise())

    def test_cancellation_after_grant_wakes_the_next_waiter(self, monkeypatch):
        async def exercise():
            entered, release = block_first_forward(monkeypatch)
            actor = NeuralActor(declaration(), seed=17)
            async with AsyncNeuralActor(
                actor, max_batch_size=1, max_pending=2
            ) as worker:
                active = asyncio.create_task(worker.predict(state(0)))
                try:
                    await asyncio.wait_for(entered.wait(), 1)
                    queued = asyncio.create_task(worker.predict(state(1)))
                    await wait_pending(worker, 2)
                    granted = asyncio.create_task(worker.predict(state(2)))
                    follower = asyncio.create_task(worker.predict(state(3)))
                    await asyncio.sleep(0)
                    queued.cancel()
                    # Removing the queued row grants the head a turn before this
                    # callback cancels that head, but before the head resumes.
                    asyncio.get_running_loop().call_soon(granted.cancel)
                    for task in (queued, granted):
                        with pytest.raises(asyncio.CancelledError):
                            await task
                    await wait_pending(worker, 2)
                    assert worker.stats().accepted == 3
                finally:
                    release.set()
                await active
                row = await follower
                torch.testing.assert_close(row, serial(actor, features(actor.spec, 3)))
                assert worker.stats().completed == 2
                assert worker.stats().cancelled == 2
                assert worker.stats().pending == 0

        asyncio.run(exercise())

    def test_mixed_queued_removal_preserves_survivor_order_and_active_slots(
        self, monkeypatch
    ):
        async def exercise():
            entered, release = block_first_forward(monkeypatch)
            infer = worker_module._infer
            native_order = []

            def recorded(actor, workload):
                native_order.extend(float(row[0]) for row in workload)
                return infer(actor, workload)

            monkeypatch.setattr(worker_module, "_infer", recorded)
            actor = NeuralActor(declaration(), seed=17)
            rows = [features(actor.spec, index) for index in range(17)]
            async with AsyncNeuralActor(
                actor, max_batch_size=3, max_pending=20
            ) as worker:
                partially_active = asyncio.create_task(
                    worker.predict_encoded_batch(torch.stack(rows[:6]))
                )
                try:
                    await asyncio.wait_for(entered.wait(), 1)
                    left = asyncio.create_task(worker.predict_encoded(rows[6]))
                    removed = asyncio.create_task(worker.predict_encoded(rows[7]))
                    cancelled_group = asyncio.create_task(
                        worker.predict_encoded_batch(torch.stack(rows[8:10]))
                    )
                    right = [
                        asyncio.create_task(worker.predict_encoded(row))
                        for row in rows[10:12]
                    ]
                    retained_group = asyncio.create_task(
                        worker.predict_encoded_batch(torch.stack(rows[12:14]))
                    )
                    await wait_pending(worker, 14)
                    for closing in (cancelled_group, removed, partially_active):
                        closing.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await closing
                    await wait_pending(worker, 8)
                    appended = asyncio.create_task(worker.predict_encoded(rows[14]))
                    appended_group = asyncio.create_task(
                        worker.predict_encoded_batch(torch.stack(rows[15:]))
                    )
                    await wait_pending(worker, 11)
                finally:
                    release.set()
                result = (
                    await left,
                    *(await asyncio.gather(*right)),
                    *(await retained_group),
                    await appended,
                    *(await appended_group),
                )
                survivors = (6, 10, 11, 12, 13, 14, 15, 16)
                assert native_order == [
                    float(rows[index][0]) for index in (0, 1, 2, *survivors)
                ]
                for index, row in zip(survivors, result, strict=True):
                    torch.testing.assert_close(row, serial(actor, rows[index]))
                stats = worker.stats()
                assert (stats.accepted, stats.completed, stats.cancelled) == (17, 8, 9)
                assert stats.pending == 0

        asyncio.run(exercise())

    def test_encoded_matrix_input_error_is_atomic_and_native_error_is_group_local(self):
        class NonfiniteActor(NeuralActor):
            def forward(self, inputs):
                bad_rows = inputs[:, 0] == 0.5
                return (
                    super()
                    .forward(inputs)
                    .masked_fill(bad_rows.unsqueeze(1), float("nan"))
                )

        actor = NonfiniteActor(declaration(), seed=17)
        matrix = torch.stack([features(actor.spec, index) for index in range(3)])

        async def exercise():
            async with AsyncNeuralActor(
                actor, max_batch_size=4, max_pending=4
            ) as worker:
                with pytest.raises(FormatError, match="feature matrix"):
                    await worker.predict_encoded_batch(matrix[0])
                with pytest.raises(FormatError, match="batch rows"):
                    await worker.predict_encoded_batch(matrix.repeat((2, 1)))
                corrupted = matrix.clone()
                corrupted[-1, 0] = float("inf")
                with pytest.raises(FormatError, match="finite"):
                    await worker.predict_encoded_batch(corrupted)
                assert worker.stats().accepted == 0
                failed, good = await asyncio.gather(
                    worker.predict_encoded_batch(matrix),
                    worker.predict(state(5)),
                    return_exceptions=True,
                )
                assert isinstance(failed, EvaluationError)
                torch.testing.assert_close(good, serial(actor, features(actor.spec, 5)))
                stats = worker.stats()
                assert (stats.failed, stats.completed, stats.pending) == (3, 1, 0)
                assert stats.batch_sizes == ((4, 1),)

        asyncio.run(exercise())

    def test_preferred_ready_size_preserves_the_larger_forward_limit(self, monkeypatch):
        async def exercise():
            armed = asyncio.Event()
            timeout_at = asyncio.timeout_at

            def observe_timer(deadline):
                armed.set()
                return timeout_at(deadline)

            monkeypatch.setattr(asyncio, "timeout_at", observe_timer)
            actor = NeuralActor(declaration(), seed=17)
            async with AsyncNeuralActor(
                actor,
                max_batch_size=8,
                preferred_batch_size=3,
                max_wait_seconds=1,
                track_timing=True,
            ) as worker:
                empty = worker.batch_timing()
                assert empty.dispatched_rows == empty.finished_batches == 0
                assert empty.mean_queue_wait_seconds is None
                assert empty.max_service_seconds is None
                first = asyncio.create_task(worker.predict(state(0)))
                await asyncio.wait_for(armed.wait(), 1)
                assert not first.done()
                next_rows = await asyncio.gather(
                    first, worker.predict(state(1)), worker.predict(state(2))
                )
                for index, row in enumerate(next_rows):
                    torch.testing.assert_close(
                        row, serial(actor, features(actor.spec, index))
                    )
                matrix = torch.stack([
                    features(actor.spec, index) for index in range(8)
                ])
                stacked = torch.stack(await worker.predict_encoded_batch(matrix))
                torch.testing.assert_close(
                    stacked, torch.stack([serial(actor, row) for row in matrix])
                )
                assert worker.stats().to_dict()["batch_sizes"] == [
                    {"size": 3, "count": 1},
                    {"size": 8, "count": 1},
                ]
                timing = worker.batch_timing()
                assert timing.to_dict()["dispatches_by_reason"] == {"ready": 2}
                assert (timing.dispatched_rows, timing.finished_batches) == (11, 2)
                assert (
                    0 <= timing.mean_queue_wait_seconds <= timing.max_queue_wait_seconds
                )
                assert 0 <= timing.mean_service_seconds <= timing.max_service_seconds

        asyncio.run(exercise())

    def test_timing_reports_window_expiry_deadline_and_graceful_flush(self):
        async def exercise():
            actor = NeuralActor(declaration(), seed=17)
            async with AsyncNeuralActor(
                actor, max_batch_size=4, track_timing=True
            ) as timer_free:
                await timer_free.predict(state(0))
                assert dict(timer_free.batch_timing().dispatches_by_reason) == {
                    "immediate": 1
                }
            async with AsyncNeuralActor(
                actor,
                max_batch_size=4,
                max_wait_seconds=0.005,
                track_timing=True,
            ) as timer:
                await timer.predict(state(1))
                assert dict(timer.batch_timing().dispatches_by_reason) == {"window": 1}
            async with AsyncNeuralActor(
                actor,
                max_batch_size=4,
                max_wait_seconds=1,
                track_timing=True,
            ) as worker:
                await worker.predict(state(2), timeout=0.25)
                pending = asyncio.create_task(worker.predict(state(3)))
                await wait_pending(worker, 1)
                await asyncio.wait_for(worker.close(), 0.75)
                torch.testing.assert_close(
                    await pending, serial(actor, features(actor.spec, 3))
                )
                assert dict(worker.batch_timing().dispatches_by_reason) == {
                    "deadline": 1,
                    "close": 1,
                }

        asyncio.run(exercise())

    def test_close_before_first_request_and_owning_event_loop(self):
        actor = NeuralActor(declaration(), seed=17)
        with pytest.raises(FormatError, match="preferred microbatch size"):
            AsyncNeuralActor(actor, max_batch_size=4, preferred_batch_size=5)
        with pytest.raises(FormatError, match="microbatch wait"):
            AsyncNeuralActor(actor, max_wait_seconds=1.01)
        worker = AsyncNeuralActor(actor)
        assert worker.batch_timing() is None

        async def close_unused():
            await worker.drain()
            await worker.close()
            with pytest.raises(ActorWorkerClosedError):
                await worker.predict(state(0))

        asyncio.run(close_unused())
        with pytest.raises(RuntimeError, match="belongs to one event loop"):
            asyncio.run(worker.predict(state(0)))

    def test_wide_typed_and_matrix_rows_share_the_native_batch(self):
        labels = [f"region-{index}" for index in range(10)]
        actor = NeuralActor(
            ActorSpec.from_dict({
                "schema": "decisiongraph.neural-actor.v2",
                "features": [{"name": "region", "type": "label", "values": labels}],
                "actions": ["allocate", "defer"],
                "hidden": [4],
            }),
            seed=17,
        )
        matrix = torch.eye(len(labels), dtype=torch.float64)[:3]

        async def exercise():
            async with AsyncNeuralActor(actor, max_batch_size=3) as worker:
                invalid = matrix.clone()
                invalid[0, 0] = float("nan")
                with pytest.raises(FormatError, match="finite"):
                    await worker.predict_encoded_batch(invalid)
                one, two = await asyncio.gather(
                    worker.predict({"region": labels[0]}),
                    worker.predict_encoded_batch(matrix[1:]),
                )
                expected = torch.stack([serial(actor, row) for row in matrix])
                torch.testing.assert_close(torch.stack((one, *two)), expected)
                assert worker.stats().batch_sizes == ((3, 1),)

        asyncio.run(exercise())

    @pytest.mark.parametrize("metadata", ["shape", "dtype"])
    def test_encoded_row_metadata_is_revalidated_after_capacity_wait(
        self, monkeypatch, metadata
    ):
        async def exercise():
            entered, release = block_first_forward(monkeypatch)
            actor = NeuralActor(declaration(), seed=17)
            async with AsyncNeuralActor(
                actor, max_batch_size=1, max_pending=1
            ) as worker:
                active = asyncio.create_task(worker.predict(state(0)))
                try:
                    await asyncio.wait_for(entered.wait(), 1)
                    invalid = features(actor.spec, 1)
                    waiting = asyncio.create_task(worker.predict_encoded(invalid))
                    await wait_pending(worker, 1)
                    if metadata == "shape":
                        invalid.resize_(1)
                    else:
                        invalid.data = invalid.to(torch.float32)
                    follower = asyncio.create_task(worker.predict(state(2)))
                    await wait_pending(worker, 1)
                finally:
                    release.set()
                await active
                invalid_result, row = await asyncio.gather(
                    waiting, follower, return_exceptions=True
                )
                assert isinstance(invalid_result, FormatError)
                assert "row metadata changed before admission" in str(invalid_result)
                torch.testing.assert_close(row, serial(actor, features(actor.spec, 2)))
                stats = worker.stats()
                assert (stats.accepted, stats.completed, stats.failed) == (2, 2, 0)
                assert (stats.model_calls, stats.pending) == (2, 0)

        asyncio.run(exercise())

    def test_matrix_metadata_is_revalidated_after_capacity_wait(self, monkeypatch):
        async def exercise():
            entered, release = block_first_forward(monkeypatch)
            actor = NeuralActor(declaration(), seed=17)
            async with AsyncNeuralActor(
                actor, max_batch_size=1, max_pending=2
            ) as worker:
                first = asyncio.create_task(worker.predict(state(0)))
                try:
                    await asyncio.wait_for(entered.wait(), 1)
                    matrix = torch.stack([
                        features(actor.spec, index) for index in (1, 2)
                    ])
                    waiting = asyncio.create_task(worker.predict_encoded_batch(matrix))
                    await wait_pending(worker, 1)
                    follower = asyncio.create_task(worker.predict(state(3)))
                    await wait_pending(worker, 1)
                    matrix.resize_(1, matrix.shape[1])
                finally:
                    release.set()
                await first
                with pytest.raises(FormatError, match="metadata changed"):
                    await waiting
                row = await follower
                torch.testing.assert_close(row, serial(actor, features(actor.spec, 3)))
                await worker.drain()
                assert (worker.stats().accepted, worker.stats().model_calls) == (2, 2)

        asyncio.run(exercise())

    @pytest.mark.parametrize("with_survivors", [False, True])
    def test_expired_and_cancelled_rows_are_skipped_before_next_batch(
        self, monkeypatch, with_survivors
    ):
        async def exercise():
            actor = NeuralActor(declaration(), seed=17)
            loop = asyncio.get_running_loop()
            dispatch = loop.run_in_executor
            clock = loop.time
            computed, release = asyncio.Event(), asyncio.Event()
            elapsed = 0.0
            cancelled = None

            async def hold_first_result(lane, call, *args):
                nonlocal elapsed
                result = await dispatch(lane, call, *args)
                if not computed.is_set():
                    computed.set()
                    await release.wait()
                    elapsed = 1.0
                    cancelled.cancel()
                return result

            monkeypatch.setattr(loop, "run_in_executor", hold_first_result)
            monkeypatch.setattr(loop, "time", lambda: clock() + elapsed)
            async with AsyncNeuralActor(
                actor, max_batch_size=2, max_pending=5, track_timing=True
            ) as worker:
                active = asyncio.create_task(worker.predict(state(0), timeout=0.5))
                try:
                    await asyncio.wait_for(computed.wait(), 1)
                    expired = asyncio.create_task(worker.predict(state(1), timeout=0.5))
                    cancelled = asyncio.create_task(worker.predict(state(2)))
                    survivors = (
                        [
                            asyncio.create_task(worker.predict(state(index)))
                            for index in (3, 4)
                        ]
                        if with_survivors
                        else []
                    )
                    await wait_pending(worker, 3 + len(survivors))
                    draining = asyncio.create_task(worker.drain())
                    await asyncio.sleep(0)
                    assert not draining.done()
                    assert worker.batch_timing().finished_batches == 0
                finally:
                    release.set()
                with pytest.raises(TimeoutError, match="deadline expired"):
                    await active
                with pytest.raises(TimeoutError, match="deadline expired"):
                    await expired
                with pytest.raises(asyncio.CancelledError):
                    await cancelled
                actual = await asyncio.gather(*survivors)
                for index, row in enumerate(actual, 3):
                    torch.testing.assert_close(
                        row, serial(actor, features(actor.spec, index))
                    )
                await asyncio.wait_for(draining, 1)
                stats = worker.stats()
                assert (stats.timed_out, stats.cancelled, stats.pending) == (2, 1, 0)
                assert stats.batch_sizes == (
                    ((1, 1), (2, 1)) if with_survivors else ((1, 1),)
                )
                assert worker.batch_timing().dispatched_rows == 1 + len(survivors)

        asyncio.run(exercise())

    def test_abort_matrix_reports_active_row_capacity_until_native_return(
        self, monkeypatch
    ):
        async def exercise():
            entered, release = block_first_forward(monkeypatch)
            actor = NeuralActor(declaration(), seed=17)
            matrix = torch.stack([features(actor.spec, index) for index in range(3)])
            worker = AsyncNeuralActor(
                actor, max_batch_size=2, max_pending=4, track_timing=True
            )
            first = asyncio.create_task(worker.predict_encoded_batch(matrix))
            try:
                await asyncio.wait_for(entered.wait(), 1)
                waiting = asyncio.create_task(worker.predict_encoded_batch(matrix[1:]))
                await wait_pending(worker, 3)
                closing = asyncio.create_task(worker.close(drain=False))
                results = await asyncio.wait_for(
                    asyncio.gather(first, waiting, return_exceptions=True),
                    1,
                )
                assert all(
                    isinstance(error, ActorWorkerClosedError) for error in results
                )
                assert not closing.done()
                assert worker.stats().pending == 2
                timing = worker.batch_timing()
                assert (timing.dispatched_rows, timing.finished_batches) == (2, 0)
                assert timing.mean_service_seconds is None
            finally:
                release.set()
                await asyncio.wait_for(worker.close(), 1)
            await closing
            stats = worker.stats()
            assert (stats.failed, stats.accepted, stats.pending, stats.model_calls) == (
                3,
                3,
                0,
                1,
            )
            assert worker.batch_timing().finished_batches == 1

        asyncio.run(exercise())

    @pytest.mark.parametrize("fault", ["dtype", "copy", "lane"])
    def test_failed_batch_counts_started_forwards_and_recovers(
        self, fault, monkeypatch
    ):
        class WrongDtype(NeuralActor):
            def forward(self, inputs):
                result = super().forward(inputs)
                if (inputs[:, 0] == -1.5).any():
                    return result.float()
                return result

        def fail_first(function):
            first = True

            def run(*args):
                nonlocal first
                if first:
                    first = False
                    raise OSError("injected backend failure")
                return function(*args)

            return run

        if fault == "copy":
            monkeypatch.setattr(
                worker_module,
                "_copy_logit_rows",
                fail_first(worker_module._copy_logit_rows),
            )
        elif fault == "lane":
            monkeypatch.setattr(
                worker_module, "_infer", fail_first(worker_module._infer)
            )
        actor_type = WrongDtype if fault == "dtype" else NeuralActor
        actor = actor_type(declaration(), seed=17)

        async def exercise():
            async with AsyncNeuralActor(actor, track_timing=True) as worker:
                with pytest.raises(EvaluationError, match="actor") as captured:
                    await worker.predict(state(0))
                stats = worker.stats()
                assert stats.failed == 1
                assert stats.model_calls == (0 if fault == "lane" else 1)
                if fault != "dtype":
                    assert isinstance(captured.value.__cause__, OSError)
                result = await worker.predict(state(1))
                torch.testing.assert_close(
                    result, serial(actor, features(actor.spec, 1))
                )
                assert worker.batch_timing().finished_batches == 2

        asyncio.run(exercise())

    def test_zero_deadline_and_nonfinite_typed_encoder_admit_no_rows(self):
        class NonfiniteEncoder(ActorSpec):
            def encode(self, inputs):
                return (float("inf"), *super().encode(inputs)[1:])

        spec = declaration()
        actor = NeuralActor(
            NonfiniteEncoder(spec.features, spec.actions, spec.hidden), seed=17
        )

        async def exercise():
            async with AsyncNeuralActor(actor) as worker:
                with pytest.raises(TimeoutError, match="deadline expired"):
                    await worker.predict(state(0), timeout=0)
                with pytest.raises(FormatError, match="finite"):
                    await worker.predict(state(0))
                stats = worker.stats()
                assert (stats.accepted, stats.timed_out, stats.model_calls) == (0, 1, 0)

        asyncio.run(exercise())
