"""Exercise the real lease broker with simulated allocation lifetimes, no models."""

import ast
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock, Thread
from uuid import uuid4

import numpy as np
import pytest


@pytest.fixture
def worker_definitions():
    # Execute the actual broker and atomic publication helper without importing
    # optional CUDA dependencies or allocating a GPU.
    tree = ast.parse((Path(__file__).parents[1] / "src/speech_to_speech/zerogpu/_worker.py").read_text())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
        and node.name
        in {
            "LeaseBroker",
            "_atomic_json",
            "_generation_options",
            "_cleanup_request_artifacts",
            "_cleanup_stale_leases",
            "_retire_lease_directory",
        }
    ]
    namespace = dict(
        Path=Path,
        Lock=Lock,
        Thread=Thread,
        np=np,
        time=time,
        json=json,
        uuid4=uuid4,
        re=__import__("re"),
        shutil=__import__("shutil"),
        log=logging.getLogger("lease-test"),
    )
    exec(compile(tree, "worker.py", "exec"), namespace)
    return namespace


@pytest.fixture
def broker_type(worker_definitions):
    return worker_definitions["LeaseBroker"]


@pytest.fixture
def atomic_json(worker_definitions):
    return worker_definitions["_atomic_json"]


def requests(directory, count=1):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        paths = list(directory.glob("*.request.json"))
        if len(paths) >= count:
            return paths
        time.sleep(0.002)
    raise AssertionError("Requests never reached simulated GPU worker")


def complete(directory, request, value):
    ident = request.name.split(".")[0]
    (directory / f"{ident}.accepted").touch()
    (directory / f"{ident}.events").write_text(
        json.dumps({"kind": "result", "value": value}) + "\n" + json.dumps({"kind": "end"}) + "\n"
    )


def test_concurrent_stages_share_allocation_and_keep_results_separate(broker_type, tmp_path):
    def runner(ident):
        directory = tmp_path / ident
        paths = requests(directory, 2)
        for request in reversed(paths):
            payload = json.loads(request.read_text())["payload"]
            complete(directory, request, payload["messages"][0])
        yield {"status": "ready"}

    broker = broker_type(runner, tmp_path, wait_timeout=3)
    with ThreadPoolExecutor(2) as pool:
        jobs = [
            pool.submit(lambda value=value: list(broker.submit("tokens", {"messages": [value]})))
            for value in ["first", "second"]
        ]
        assert [job.result(timeout=4)[0]["value"] for job in jobs] == ["first", "second"]
    assert broker.leases_started == 1


def test_retired_lease_retries_only_unaccepted_command(broker_type, tmp_path):
    leases = []

    def runner(ident):
        directory = tmp_path / ident
        leases.append(ident)
        request = requests(directory)[0]
        if len(leases) == 1:
            (directory / "closed").touch()
        else:
            complete(directory, request, "renewed")
        yield {"status": "ready"}

    broker = broker_type(runner, tmp_path, wait_timeout=3)
    assert list(broker.submit("tokens", {})) == [{"kind": "result", "value": "renewed"}]
    assert broker.leases_started == 2


def test_accepted_work_is_never_replayed_when_worker_dies(broker_type, tmp_path):
    def runner(ident):
        directory = tmp_path / ident
        request = requests(directory)[0]
        (directory / (request.name.split(".")[0] + ".accepted")).touch()
        yield {"status": "ready"}

    broker = broker_type(runner, tmp_path, wait_timeout=3)
    with pytest.raises(RuntimeError, match="before completing an accepted operation"):
        list(broker.submit("tokens", {}))
    assert broker.leases_started == 1


def test_allocation_failure_reaches_every_waiter(broker_type, tmp_path):
    def runner(ident):
        requests(tmp_path / ident, 2)
        raise RuntimeError("quota unavailable")
        yield  # This runner has the decorated generator's contract.

    broker = broker_type(runner, tmp_path, wait_timeout=3)
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(lambda: list(broker.submit("tokens", {}))) for _ in range(2)]
        for job in jobs:
            with pytest.raises(RuntimeError, match="quota unavailable"):
                job.result(timeout=4)
    assert broker.leases_started == 1


def test_silent_worker_has_bounded_wait(broker_type, tmp_path):
    release = Event()

    def runner(ident):
        yield {"status": "ready"}
        release.wait(2)

    broker = broker_type(runner, tmp_path, wait_timeout=0.05)
    try:
        with pytest.raises(TimeoutError, match="Timed out waiting"):
            list(broker.submit("tokens", {}))
    finally:
        release.set()


def test_prepare_waits_for_true_marker_and_reuses_live_allocation(broker_type, atomic_json, tmp_path, monkeypatch):
    warming, release, finish = Event(), Event(), Event()
    writing, publish = Event(), Event()
    write_text = Path.write_text

    def paused_write(path, data, *args, **kwargs):
        if path.name.startswith("ready.json.") and path.suffix == ".tmp":
            # Hold an incomplete temporary file open while prepare() polls.
            path.touch()
            writing.set()
            assert publish.wait(2)
        return write_text(path, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", paused_write)

    def runner(ident):
        warming.set()
        assert release.wait(2)
        atomic_json(tmp_path / ident / "ready.json", {"models": ["stt", "llm", "tts"]})
        yield {"status": "ready"}
        finish.wait(2)

    broker = broker_type(runner, tmp_path, wait_timeout=1)
    try:
        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(broker.prepare)
            assert warming.wait(1)
            assert not job.done()
            release.set()
            assert writing.wait(1)
            assert not (broker.current / "ready.json").exists()
            assert not job.done()
            publish.set()
            assert job.result(timeout=2)["models"] == ["stt", "llm", "tts"]
            assert broker.prepare()["models"] == ["stt", "llm", "tts"]
            assert broker.leases_started == 1
    finally:
        release.set()
        publish.set()
        finish.set()
        # Let the broker finish writing lifecycle markers before tmp_path cleanup.
        deadline = time.monotonic() + 2
        while broker.current is not None and not (broker.current / "finished").exists():
            assert time.monotonic() < deadline, "Simulated worker did not finish"
            time.sleep(0.002)


def test_prepare_surfaces_failure_and_bounds_wait(broker_type, tmp_path):
    def fail(ident):
        raise RuntimeError("warmup failed")
        yield

    with pytest.raises(RuntimeError, match="warmup failed"):
        broker_type(fail, tmp_path).prepare()
    finish = Event()

    def silent(ident):
        yield {"status": "starting"}
        finish.wait(2)

    broker = broker_type(silent, tmp_path, wait_timeout=0.03)
    try:
        with pytest.raises(TimeoutError, match="Timed out preparing"):
            broker.prepare()
        assert (broker.current / "stop").exists()
        assert broker.leases_started == 1
    finally:
        finish.set()


def _late_failure_path():
    """A Path type whose first look at failure.json waits for the driver to finish, then misses it.

    That is the interleaving where the worker fails between a waiter's failure check and its
    closed/finished check.
    """

    class LatePath(type(Path())):
        missed = False

        def exists(self, *args, **kwargs):
            if self.name == "failure.json" and not LatePath.missed:
                LatePath.missed = True
                deadline = time.monotonic() + 2
                while not (self.parent / "finished").exists():
                    assert time.monotonic() < deadline, "driver never finished"
                    time.sleep(0.002)
                return False
            return super().exists(*args, **kwargs)

    return LatePath


def test_prepare_reports_a_failure_written_between_its_checks(worker_definitions, tmp_path, monkeypatch):
    def fail(ident):
        raise RuntimeError("warmup failed")
        yield

    monkeypatch.setitem(worker_definitions, "Path", _late_failure_path())
    with pytest.raises(RuntimeError, match="warmup failed"):
        worker_definitions["LeaseBroker"](fail, tmp_path).prepare()


def test_submit_reports_a_failure_written_between_its_checks(worker_definitions, tmp_path, monkeypatch):
    def runner(ident):
        directory = tmp_path / ident
        request = requests(directory)[0]
        (directory / (request.name.split(".")[0] + ".accepted")).touch()
        raise RuntimeError("worker crashed")
        yield

    monkeypatch.setitem(worker_definitions, "Path", _late_failure_path())
    broker = worker_definitions["LeaseBroker"](runner, tmp_path, wait_timeout=3)
    with pytest.raises(RuntimeError, match="worker crashed"):
        list(broker.submit("tokens", {}))


@pytest.mark.parametrize("accepted", [False, True])
def test_cancel_pending_command_returns_before_worker_and_leaves_tombstone(broker_type, tmp_path, accepted):
    entered, release, cancelled = Event(), Event(), Event()

    def runner(ident):
        directory = tmp_path / ident
        request = requests(directory)[0]
        if accepted:
            (directory / (request.name.split(".")[0] + ".accepted")).touch()
        entered.set()
        assert release.wait(3)
        yield {"status": "ready"}

    broker = broker_type(runner, tmp_path, wait_timeout=3)
    try:
        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(lambda: list(broker.submit("synthesize", {}, cancelled=cancelled.is_set)))
            try:
                assert entered.wait(1)
                cancelled.set()
                assert job.result(timeout=0.5) == []
                assert list(broker.current.glob("*.abandoned"))
                assert not (broker.current / "finished").exists()
            finally:
                release.set()
    finally:
        release.set()
        deadline = time.monotonic() + 2
        while broker.current is not None and not (broker.current / "finished").exists():
            assert time.monotonic() < deadline
            time.sleep(0.002)


def test_cancel_before_submission_does_not_allocate(broker_type, tmp_path):
    def runner(ident):
        pytest.fail("Cancelled request must not allocate a GPU")
        yield

    broker = broker_type(runner, tmp_path)
    assert list(broker.submit("synthesize", {}, cancelled=lambda: True)) == []
    assert broker.current is None


def test_generation_options_forward_extra_keys_and_default_max_tokens(worker_definitions):
    options = worker_definitions["_generation_options"](
        {"temperature": 0.7, "min_new_tokens": 8, "enable_thinking": True, "streamer": object()}
    )
    assert options["temperature"] == 0.7
    assert options["min_new_tokens"] == 8
    assert options["max_new_tokens"] == 1024
    assert options["do_sample"] is False
    assert "enable_thinking" not in options
    assert "streamer" not in options


def test_completed_request_artifacts_are_removed_while_lease_stays_up(broker_type, tmp_path):
    finish = Event()

    def runner(ident):
        directory = tmp_path / ident
        request = requests(directory)[0]
        complete(directory, request, "done")
        yield {"status": "ready"}
        finish.wait(2)

    broker = broker_type(runner, tmp_path, wait_timeout=3)
    try:
        assert list(broker.submit("tokens", {})) == [{"kind": "result", "value": "done"}]
        assert not list(broker.current.glob("*.request.json"))
        assert not list(broker.current.glob("*.events"))
        assert not list(broker.current.glob("*.accepted"))
        assert broker.current.is_dir()
    finally:
        finish.set()
        deadline = time.monotonic() + 2
        while broker.current is not None and broker.current.exists():
            if time.monotonic() >= deadline:
                raise AssertionError("retired lease directory was not removed")
            time.sleep(0.002)


def test_stale_lease_directories_are_removed_on_default_broker_startup(worker_definitions, tmp_path, monkeypatch):
    stale = tmp_path / ("a" * 32)
    stale.mkdir()
    (stale / "leftover.npy").write_bytes(b"x")
    leftover = tmp_path / "not-a-lease"
    leftover.mkdir()
    worker_definitions["_cleanup_stale_leases"](tmp_path)
    assert not stale.exists()
    assert leftover.exists()


def test_retired_lease_directory_is_removed_after_waiters_finish(broker_type, tmp_path):
    def runner(ident):
        directory = tmp_path / ident
        request = requests(directory)[0]
        complete(directory, request, "ok")
        yield {"status": "ready"}

    broker = broker_type(runner, tmp_path, wait_timeout=3)
    assert list(broker.submit("tokens", {})) == [{"kind": "result", "value": "ok"}]
    deadline = time.monotonic() + 2
    while any(path.is_dir() and len(path.name) == 32 for path in tmp_path.iterdir()):
        if time.monotonic() >= deadline:
            raise AssertionError("lease directory remained after the worker finished")
        time.sleep(0.002)
    assert broker.current is None
