"""Load-path guards for meaning.py (finding R9 of the hub-free-loads review).

No standing test failed if these loads went back to a Hub name: the pin tests
read config._commit_hash from the loaded snapshot path by construction. These
tests stub the resolver and the load calls, record the first argument each
load receives, and assert it is the resolved sentinel path -- never the hub
id. CPU only; no model and no network.
"""

import types

import numpy as np
import pytest


def test_b_score_passes_resolved_path_as_model_type(monkeypatch):
    """bert_score.score receives model_type=<resolved mBERT path>, layer 9,
    slow tokenizer -- the by-path form of the old lang='ru' load."""
    from tst_utils.eval.metrics import meaning as meaning_module

    sentinel = "/snap/bert-base-multilingual-cased"
    resolver_calls = []
    seen = {}

    def fake_resolve(hub_id):
        resolver_calls.append(hub_id)
        return sentinel

    class FakeF1:
        def numpy(self):
            return np.array([0.5])

    def fake_score(*args, **kwargs):
        seen.update(kwargs)
        return None, None, FakeF1()

    monkeypatch.setattr(meaning_module, "resolve_snapshot", fake_resolve)
    monkeypatch.setattr(meaning_module, "bert_score",
                        types.SimpleNamespace(score=fake_score))

    result = meaning_module.b_score(["Маша читает книгу."],
                                     ["Маша дома читает книгу."])

    assert resolver_calls == ["bert-base-multilingual-cased"]
    assert seen["model_type"] == sentinel
    assert seen["num_layers"] == 9
    assert seen["use_fast_tokenizer"] is False
    assert "lang" not in seen
    assert result.tolist() == [0.5]


class _StopComputation(Exception):
    """Sentinel raised by the fake tokenizer load so no real compute runs."""


def test_calc_labse_embeddings_loads_from_resolved_path(monkeypatch):
    """Both LaBSE loads (AutoModel, AutoTokenizer) receive the resolver's
    path, never the hub id. The tokenizer stub raises a sentinel after
    recording, so no embedding compute runs."""
    from tst_utils.eval.metrics import meaning as meaning_module
    from tst_utils.eval.model_names import LABSE_MODEL_NAME

    sentinel = "/snap/labse"
    resolver_calls = []
    load_calls = []

    def fake_resolve(hub_id):
        resolver_calls.append(hub_id)
        return sentinel

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, first, *args, **kwargs):
            load_calls.append(first)
            return _FakeLaBSEModel()

    class FakeAutoTokenizer:
        @classmethod
        def from_pretrained(cls, first, *args, **kwargs):
            load_calls.append(first)
            raise _StopComputation

    class _FakeLaBSEModel:
        def to(self, device):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(meaning_module, "resolve_snapshot", fake_resolve)
    monkeypatch.setattr(meaning_module, "AutoModel", FakeAutoModel)
    monkeypatch.setattr(meaning_module, "AutoTokenizer", FakeAutoTokenizer)

    with pytest.raises(_StopComputation):
        meaning_module.calc_labse_embeddings(["Привет, мир."])

    assert resolver_calls == [LABSE_MODEL_NAME]
    assert load_calls == [sentinel, sentinel]
