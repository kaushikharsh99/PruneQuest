from types import SimpleNamespace

from prunequest.reporting import perf_benchmark as perf


class FakeTensor:
    def __init__(self, shape):
        self.shape = shape
    def to(self, device):
        return self

class FakeModel:
    config = SimpleNamespace(vocab_size=10)
    def __init__(self, events):
        self.events = events
    def eval(self):
        return self
    def __call__(self, **kwargs):
        self.events.append("prefill")
    def generate(self, *args, **kwargs):
        self.events.append("generate")
        return FakeTensor((1, 5))

def run_benchmark(monkeypatch, device):
    events = []
    ticks = iter(range(4))
    def clock():
        events.append("clock")
        return next(ticks)
    def record(name):
        def inner(target):
            events.append((name, target))
            return 1024 ** 3 if name == "peak" else None
        return inner
    monkeypatch.setattr(perf, "time", SimpleNamespace(perf_counter=clock))
    monkeypatch.setattr(perf.torch, "randint", lambda *a, **kw: FakeTensor((1, 3)))
    monkeypatch.setattr(perf.torch, "ones_like", lambda x: FakeTensor(x.shape))
    monkeypatch.setattr(perf.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(perf.torch.cuda, "synchronize", record("sync"))
    monkeypatch.setattr(perf.torch.cuda, "reset_peak_memory_stats", record("reset"))
    monkeypatch.setattr(perf.torch.cuda, "max_memory_allocated", record("peak"))
    config = perf.PerfBenchmarkConfig(warmup_runs=1, repeat_runs=1, prompt_length=3, max_new_tokens=2, device=device)
    metrics = perf.InferencePerfBenchmarker.measure_model(FakeModel(events), SimpleNamespace(), config)
    return events, metrics

def test_cuda_timing_waits_for_each_operation(monkeypatch):
    events, metrics = run_benchmark(monkeypatch, "cuda:1")
    assert events == [
        "prefill", "generate", ("sync", "cuda:1"), ("reset", "cuda:1"),
        ("sync", "cuda:1"), "clock", "prefill", ("sync", "cuda:1"), "clock",
        ("sync", "cuda:1"), "clock", "generate", ("sync", "cuda:1"), "clock",
        ("peak", "cuda:1"),
    ]
    assert metrics.prefill_latency_ms == 1000.0
    assert metrics.decode_tokens_per_sec == 2.0
    assert metrics.peak_memory_gb == 1.0

def test_cpu_timing_does_not_call_cuda(monkeypatch):
    events, metrics = run_benchmark(monkeypatch, "cpu")
    assert events == [
        "prefill", "generate", "clock", "prefill", "clock", "clock", "generate", "clock"
    ]
    assert metrics.prefill_latency_ms == 1000.0
    assert metrics.decode_tokens_per_sec == 2.0
    assert metrics.peak_memory_gb == 0.0
    
