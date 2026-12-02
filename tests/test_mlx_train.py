from types import SimpleNamespace

from hanparse_vl.mlx_train import (
    _eager_load,
    _first_batch_hook,
    _limit_prep_cache,
    _patch_engine,
    _warm_params,
    _wire_memory,
)


class Arr:
    def __init__(self, name):
        self.name = name

    def sum(self):
        return f"sum:{self.name}"


class FakeMx:
    def __init__(self):
        self.evaluated = []
        self.calls = []
        self.wired = None

    def load(self, path, return_metadata=False):
        arrays = {"a": f"arr:{path}"}
        return (arrays, {"iteration": "20"}) if return_metadata else arrays

    def eval(self, xs):
        self.evaluated.append(xs)

    def synchronize(self):
        self.calls.append("sync")

    def clear_cache(self):
        self.calls.append("clear")

    def device_info(self):
        return {"max_recommended_working_set_size": 12 * 2**30}

    def set_wired_limit(self, n):
        self.wired = n

    def set_cache_limit(self, n):
        prev = getattr(self, "cache_limit", 30 * 2**30)
        self.cache_limit = n
        self.calls.append(f"cache:{n}")
        return prev


def test_state_file_is_evaluated_right_after_load():
    mx = FakeMx()
    _eager_load(mx)
    arrays, meta = mx.load("/runs/e014/paused/trainer_state.safetensors", return_metadata=True)
    assert meta == {"iteration": "20"}
    assert mx.evaluated == [[arrays["a"]]]


def test_adapter_file_is_also_evaluated():
    mx = FakeMx()
    _eager_load(mx)
    arrays = mx.load("/runs/e014/adapters.safetensors")
    assert mx.evaluated == [[arrays["a"]]]


def test_other_files_stay_lazy():
    mx = FakeMx()
    _eager_load(mx)
    mx.load("/runs/e014/weights.npz")
    assert mx.evaluated == []


def test_wire_memory_uses_recommended_size_and_can_be_disabled():
    mx = FakeMx()
    assert _wire_memory(mx, env={}) is None          # 기본은 끔(E-016 첫 시도 GPU 메모리 부족)
    assert mx.wired is None
    assert _wire_memory(mx, env={"HANPARSE_WIRED": "1"}) == 12 * 2**30
    assert mx.wired == 12 * 2**30
    mx2 = FakeMx()
    assert _wire_memory(mx2, env={"HANPARSE_WIRED": "0"}) is None
    assert mx2.wired is None


def test_wire_memory_skips_when_api_missing():
    assert _wire_memory(SimpleNamespace(), env={}) is None


def test_warm_params_touches_every_array_in_chunks():
    mx = FakeMx()
    model = SimpleNamespace(parameters=lambda: {"a": Arr("a"), "l": [{"w": Arr("w")}, Arr("b")], "c": {"d": Arr("d")}})
    assert _warm_params(mx, model, chunk=3) == 4
    assert mx.evaluated == [["sum:a", "sum:w", "sum:b"], ["sum:d"]]
    assert mx.calls == ["sync", "clear"]


def test_first_batch_hook_only_on_training_stream():
    seen = []

    def batches(dataset, train=False, seed=None):
        return iter([1, 2, 3])

    hooked = _first_batch_hook(batches, seen.append)
    assert list(hooked(None, train=False)) == [1, 2, 3]
    assert seen == []
    it = hooked(None, train=True, seed=15)
    assert seen == []  # lazy until the first batch is pulled
    assert next(it) == 1
    assert len(seen) == 1 and seen[0] >= 0
    assert list(it) == [2, 3]
    assert len(seen) == 1


def test_patch_engine_warms_before_first_step_and_restores_batches():
    mx = FakeMx()
    order = []
    model = SimpleNamespace(parameters=lambda: {"w": Arr("w")})

    def batches(dataset, train=False, seed=None):
        return iter(["b1", "b2"])

    task = SimpleNamespace(batches=batches)

    def orig_train(model, optimizer, train_ds, val_ds, args, task, cb=None, seed=None, **kw):
        it = task.batches(train_ds, train=True, seed=seed)
        order.append(next(it))
        order.append(list(mx.evaluated))
        return {"ok": True}

    engine = SimpleNamespace(train=orig_train)
    logs = []
    _patch_engine(engine, mx, log=logs.append)
    assert engine.train(model, None, [0], None, None, task, None, 15, accumulation=None) == {"ok": True}
    assert order == ["b1", [["sum:w"]]]
    assert task.batches is batches
    assert len(logs) == 1 and "warmed 1 arrays" in logs[0]


def test_prep_cache_limit_default_override_and_off():
    mx = FakeMx()
    assert _limit_prep_cache(mx, env={}) == 30 * 2**30
    assert mx.cache_limit == 2**30
    assert _limit_prep_cache(mx, env={"HANPARSE_PREP_CACHE_GB": "0.5"}) == 2**30
    assert mx.cache_limit == 2**29
    mx2 = FakeMx()
    assert _limit_prep_cache(mx2, env={"HANPARSE_PREP_CACHE_GB": "0"}) is None
    assert not hasattr(mx2, "cache_limit")
    assert _limit_prep_cache(SimpleNamespace(), env={}) is None


def test_patch_engine_restores_cache_limit_before_warming():
    mx = FakeMx()
    model = SimpleNamespace(parameters=lambda: {"w": Arr("w")})
    task = SimpleNamespace(batches=lambda dataset, train=False, seed=None: iter(["b1"]))

    def orig_train(model, optimizer, train_ds, val_ds, args, task, cb=None, seed=None, **kw):
        return next(task.batches(train_ds, train=True, seed=seed))

    engine = SimpleNamespace(train=orig_train)
    _patch_engine(engine, mx, log=lambda m: None, restore_cache=7)
    assert engine.train(model, None, [0], None, None, task) == "b1"
    assert mx.calls[0] == "cache:7" and mx.calls[1:] == ["sync", "clear"]
