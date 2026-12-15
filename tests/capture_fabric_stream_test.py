"""CPU contracts for caller-owned capture streams and asynchronous ordering."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from fabrics_sim.utils import utils


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    events = []

    class Stream:
        def __init__(self, device: str | torch.device = "cuda:0") -> None:
            self.device = torch.device(device)
            self.cuda_stream = id(self)
            self.waited = []
            self.ready = False

        def wait_stream(self, other: "Stream") -> None:
            events.append(("wait", self, other))
            self.waited.append(other)
            self.ready = other.ready

    producer = Stream()
    producer.ready = True
    previous_warp = Stream()
    state = SimpleNamespace(torch_stream=producer, warp_stream=previous_warp)
    created = []

    def new_stream(device: str | torch.device) -> Stream:
        stream = Stream(device)
        created.append(stream)
        return stream

    @contextmanager
    def torch_stream(stream: Stream):
        previous = state.torch_stream
        state.torch_stream = stream
        try:
            yield
        finally:
            state.torch_stream = previous

    @contextmanager
    def warp_stream(stream: Stream, sync_exit: bool = False):
        previous = state.warp_stream
        state.warp_stream = stream
        try:
            yield
        finally:
            if sync_exit:
                previous.wait_stream(stream)
            state.warp_stream = previous

    @contextmanager
    def capture(graph: SimpleNamespace, stream: Stream):
        events.append(("capture_begin", stream))
        with torch_stream(stream):
            yield
        events.append(("capture_end", stream))

    class Fabric:
        calls = 0
        require_ready = False
        fail_on_call = 0

        def set_features(self, *args, **kwargs) -> None:
            self.calls += 1
            events.append(("features", state.torch_stream, state.warp_stream))
            assert state.torch_stream is state.warp_stream
            if self.require_ready:
                assert state.torch_stream.ready, "warmup read before the producer dependency"
            if self.calls == self.fail_on_call:
                raise RuntimeError("fabric failed")

    class Integrator:
        def step(self, q, qd, qdd, dt):
            events.append(("step", state.torch_stream))
            return q, qd, qdd

    monkeypatch.setattr(
        utils,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(
                Stream=new_stream,
                current_stream=lambda device: producer,
                stream=torch_stream,
                CUDAGraph=SimpleNamespace,
                graph=capture,
            )
        ),
    )
    monkeypatch.setattr(
        utils,
        "wp",
        SimpleNamespace(stream_from_torch=lambda stream: stream, ScopedStream=warp_stream),
    )
    tensor = torch.ones(1)
    fabric = Fabric()
    return SimpleNamespace(
        events=events,
        Stream=Stream,
        producer=producer,
        previous_warp=previous_warp,
        state=state,
        created=created,
        fabric=fabric,
        args=(fabric, tensor, tensor, tensor, 0.01, Integrator(), [], "cuda:0"),
    )


def test_default_callers_receive_independent_streams(runtime: SimpleNamespace) -> None:
    utils.capture_fabric(*runtime.args)
    utils.capture_fabric(*runtime.args)
    assert len(runtime.created) == 2
    assert runtime.created[0] is not runtime.created[1]


@pytest.mark.parametrize("dictionary_inputs", [False, True])
def test_explicit_stream_is_used_for_all_warmup_and_capture_work(
    runtime: SimpleNamespace, dictionary_inputs: bool
) -> None:
    stream = runtime.Stream()
    args = list(runtime.args)
    if dictionary_inputs:
        args[6] = {"targets": {}, "common_inputs": {}}
    utils.capture_fabric(*args, capture_stream=stream)
    assert runtime.created == []
    features = [event for event in runtime.events if event[0] == "features"]
    assert features == [("features", stream, stream)] * 4


def test_producer_dependency_precedes_first_warmup_read(runtime: SimpleNamespace) -> None:
    runtime.fabric.require_ready = True
    utils.capture_fabric(*runtime.args)
    stream = runtime.created[0]
    assert runtime.events.index(("wait", stream, runtime.producer)) < runtime.events.index(
        ("features", stream, stream)
    )


@pytest.mark.parametrize("fail_on_call", [0, 1, 4])
def test_dependencies_and_contexts_restore_on_success_or_failure(
    runtime: SimpleNamespace, fail_on_call: int
) -> None:
    runtime.fabric.fail_on_call = fail_on_call
    if fail_on_call:
        with pytest.raises(RuntimeError, match="fabric failed"):
            utils.capture_fabric(*runtime.args)
    else:
        utils.capture_fabric(*runtime.args)
    stream = runtime.created[0]
    assert runtime.state.torch_stream is runtime.producer
    assert runtime.state.warp_stream is runtime.previous_warp
    assert runtime.producer.waited == [stream]
    assert runtime.previous_warp.waited == [stream]
    assert runtime.events[-1] == ("wait", runtime.producer, stream)


def test_wrong_device_rejected_before_fabric_or_stream_work(runtime: SimpleNamespace) -> None:
    stream = runtime.Stream("cuda:1")
    with pytest.raises(ValueError, match="cuda:1.*cuda:0"):
        utils.capture_fabric(*runtime.args, capture_stream=stream)
    assert runtime.events == []
    assert runtime.created == []


def test_default_stream_rejected_before_warmup(runtime: SimpleNamespace) -> None:
    stream = runtime.Stream()
    stream.cuda_stream = 0
    with pytest.raises(ValueError, match="non-default"):
        utils.capture_fabric(*runtime.args, capture_stream=stream)
    assert runtime.events == []
    assert runtime.fabric.calls == 0
