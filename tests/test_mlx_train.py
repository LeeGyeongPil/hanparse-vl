from hanparse_vl.mlx_train import _eager_state_load


class FakeMx:
    def __init__(self):
        self.evaluated = []

    def load(self, path, return_metadata=False):
        arrays = {"a": f"arr:{path}"}
        return (arrays, {"iteration": "20"}) if return_metadata else arrays

    def eval(self, xs):
        self.evaluated.append(xs)


def test_state_file_is_evaluated_right_after_load():
    mx = FakeMx()
    _eager_state_load(mx)
    arrays, meta = mx.load("/runs/e014/paused/trainer_state.safetensors", return_metadata=True)
    assert meta == {"iteration": "20"}
    assert mx.evaluated == [[arrays["a"]]]


def test_other_files_stay_lazy():
    mx = FakeMx()
    _eager_state_load(mx)
    mx.load("/runs/e014/paused/adapters.safetensors")
    assert mx.evaluated == []
