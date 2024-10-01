import asyncio
from threading import Event

import pytest

from ldp import EvaluationError, FormatError

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None

if torch is not None:
    from ldp.neural import (
        ActorSpec,
        ActorWorkerClosedError,
        AsyncNeuralActor,
        NeuralActor,
    )
    from ldp.neural import async_actor as worker_module


def declaration():
    return ActorSpec.from_dict({
        "schema": "ldp.neural-actor.v2",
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
                "schema": "ldp.neural-actor.v2",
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
