"""Tests for the scorer snapshot resolver (task 2026-12-13, S2).

No model and no network: fake snapshot folders are built under a tmp
`HF_HUB_CACHE` in the real hub cache layout. Strict mode is read from
`huggingface_hub.constants` at import, so the strict/clamp cases run in a
fresh subprocess with the environment set; the warm-online case runs under
a socket guard in its subprocess and asserts 0 attempts.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from tst_utils.eval import local_snapshots
from tst_utils.eval.local_snapshots import (
    ScorerSnapshotMissingError,
    is_strict,
    resolve_snapshot,
)
from tst_utils.eval.model_names import SCORER_SNAPSHOTS

HUB_ID = "cointegrated/rubert-tiny2"
ENTRY = SCORER_SNAPSHOTS[HUB_ID]
SHA = ENTRY["revision"]
FILES = ENTRY["files"]
REPO_ROOT = Path(__file__).resolve().parents[3]

RESOLVE_SNIPPET = """
import json
import os

from huggingface_hub.errors import LocalEntryNotFoundError

from tst_utils.eval.local_snapshots import is_strict, resolve_snapshot

out = {"is_strict": is_strict()}
try:
    out["folder"] = resolve_snapshot(os.environ["TEST_HUB_ID"])
except Exception as exc:
    out["raised"] = {
        "type": type(exc).__name__,
        "message": str(exc),
        "hub_id": getattr(exc, "hub_id", None),
        "revision": getattr(exc, "revision", None),
        "missing_files": getattr(exc, "missing_files", None),
        "is_local_entry": isinstance(exc, LocalEntryNotFoundError),
        "is_value_error": isinstance(exc, ValueError),
    }
print(json.dumps(out))
"""

GUARDED_RESOLVE_SNIPPET = """
import json
import os
import socket

attempts = []


def guarded_getaddrinfo(*args, **kwargs):
    attempts.append(("getaddrinfo", repr(args[0] if args else kwargs.get("host"))))
    raise OSError("guarded by test_local_snapshots")


def guarded_connect(self, address):
    attempts.append(("connect", repr(address)))
    raise OSError("guarded by test_local_snapshots")


socket.getaddrinfo = guarded_getaddrinfo
socket.socket.connect = guarded_connect
socket.socket.connect_ex = guarded_connect

from tst_utils.eval.local_snapshots import is_strict, resolve_snapshot

out = {"is_strict": is_strict(), "attempts": attempts}
try:
    out["folder"] = resolve_snapshot(os.environ["TEST_HUB_ID"])
except Exception as exc:
    out["raised"] = {"type": type(exc).__name__, "message": str(exc)}
print(json.dumps(out))
"""

COLD_SNIPPET = """
import json
import os
from pathlib import Path

from huggingface_hub.errors import LocalEntryNotFoundError

from tst_utils.eval import local_snapshots
from tst_utils.eval.local_snapshots import is_strict, resolve_snapshot
from tst_utils.eval.model_names import SCORER_SNAPSHOTS

hub_id = os.environ["TEST_HUB_ID"]
entry = SCORER_SNAPSHOTS[hub_id]
cache = Path(os.environ["HF_HUB_CACHE"])
folder = cache / ("models--" + hub_id.replace("/", "--")) / "snapshots" / entry["revision"]
calls = []


def fake_snapshot_download(repo_id, revision=None, local_files_only=False,
                           allow_patterns=None, **kwargs):
    calls.append({
        "repo_id": repo_id,
        "revision": revision,
        "local_files_only": local_files_only,
        "allow_patterns": allow_patterns,
    })
    if local_files_only:
        raise LocalEntryNotFoundError("not cached (fake)")
    names = entry["files"][:1] if os.environ.get("FAKE_DOWNLOAD_PARTIAL") else entry["files"]
    for name in names:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fake\\n", encoding="utf-8")
    return str(folder)


local_snapshots.snapshot_download = fake_snapshot_download

out = {"is_strict": is_strict(), "calls": calls}
try:
    out["folder"] = resolve_snapshot(hub_id)
except Exception as exc:
    out["raised"] = {
        "type": type(exc).__name__,
        "message": str(exc),
        "missing_files": getattr(exc, "missing_files", None),
    }
out["calls"] = calls
print(json.dumps(out))
"""

IS_STRICT_SNIPPET = """
import json

from tst_utils.eval.local_snapshots import is_strict

print(json.dumps({"is_strict": is_strict()}))
"""


def make_fake_snapshot(cache_root, hub_id, files_to_create):
    entry = SCORER_SNAPSHOTS[hub_id]
    folder = (
        Path(cache_root)
        / ("models--" + hub_id.replace("/", "--"))
        / "snapshots"
        / entry["revision"]
    )
    folder.mkdir(parents=True, exist_ok=True)
    for name in files_to_create:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fake\n", encoding="utf-8")
    refs = folder.parents[1] / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text(entry["revision"], encoding="utf-8")
    return folder


def run_subprocess(code, cache_root, env_extra):
    env = os.environ.copy()
    env.pop("HF_HUB_OFFLINE", None)
    env.pop("TP_REQUIRE_CACHED_MODELS", None)
    env["HF_HUB_CACHE"] = str(cache_root)
    env["TEST_HUB_ID"] = HUB_ID
    pythonpath = str(REPO_ROOT)
    if env.get("PYTHONPATH"):
        pythonpath += os.pathsep + env["PYTHONPATH"]
    env["PYTHONPATH"] = pythonpath
    env.update(env_extra)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=180,
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    return json.loads(lines[-1])


# --- registry / error shape (in-process, no filesystem) --------------------


def test_registry_shape():
    assert len(SCORER_SNAPSHOTS) == 6
    for hub_id, entry in SCORER_SNAPSHOTS.items():
        assert len(entry["revision"]) == 40, hub_id
        int(entry["revision"], 16)
        files = entry["files"]
        assert files and len(files) == len(set(files)), hub_id
        for name in files:
            if "/" not in name:  # root-level denies are anchored at the root
                assert name not in {"pytorch_model.bin", "README.md", ".gitattributes"}
                assert not name.endswith(".msgpack")
                assert not name.endswith(".h5")
    # The root-anchored deny keeps LaBSE's dense weights.
    assert "2_Dense/pytorch_model.bin" in SCORER_SNAPSHOTS["cointegrated/LaBSE-en-ru"]["files"]
    # S2 finding (2026-12-15): tiny2's entry excludes the sentence-transformers
    # files and .gitignore that no in-scope load reads; exactly 6 files remain.
    tiny2_files = SCORER_SNAPSHOTS[HUB_ID]["files"]
    assert tiny2_files == [
        "config.json",
        "model.safetensors",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
    ]
    assert set(tiny2_files).isdisjoint(
        {
            ".gitignore",
            "1_Pooling/config.json",
            "modules.json",
            "sentence_bert_config.json",
            "tinybert-ru-labse-adapter-v2.pt",
        }
    )


def test_error_is_local_entry_not_found_and_value_error():
    assert issubclass(ScorerSnapshotMissingError, LocalEntryNotFoundError)
    assert issubclass(ScorerSnapshotMissingError, ValueError)
    exc = ScorerSnapshotMissingError(HUB_ID, SHA, ["vocab.txt"])
    assert exc.hub_id == HUB_ID
    assert exc.revision == SHA
    assert exc.missing_files == ["vocab.txt"]
    assert HUB_ID in str(exc) and SHA in str(exc) and "vocab.txt" in str(exc)


def test_unknown_model_raises_value_error_naming_registry():
    with pytest.raises(ValueError, match="SCORER_SNAPSHOTS") as excinfo:
        resolve_snapshot("unknown/some-model")
    assert "unknown/some-model" in str(excinfo.value)


def test_is_strict_env_parsing(monkeypatch):
    monkeypatch.setattr(local_snapshots.constants, "HF_HUB_OFFLINE", False)
    for value, expected in [
        ("1", True),
        ("true", True),
        ("YES", True),
        ("on", True),
        ("0", False),
        ("false", False),
        ("", False),
    ]:
        monkeypatch.setenv("TP_REQUIRE_CACHED_MODELS", value)
        assert is_strict() is expected, value
    monkeypatch.delenv("TP_REQUIRE_CACHED_MODELS", raising=False)
    assert is_strict() is False
    # The variable can only turn strict on.
    monkeypatch.setattr(local_snapshots.constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setenv("TP_REQUIRE_CACHED_MODELS", "0")
    assert is_strict() is True


# --- subprocess cases (strict mode is frozen at import) ---------------------


def test_clamp_hf_hub_offline_wins_over_env_zero(tmp_path):
    out = run_subprocess(
        IS_STRICT_SNIPPET,
        tmp_path,
        {"HF_HUB_OFFLINE": "1", "TP_REQUIRE_CACHED_MODELS": "0"},
    )
    assert out["is_strict"] is True


def test_env_turns_strict_on_when_hub_online(tmp_path):
    out = run_subprocess(
        IS_STRICT_SNIPPET,
        tmp_path,
        {"HF_HUB_OFFLINE": "0", "TP_REQUIRE_CACHED_MODELS": "1"},
    )
    assert out["is_strict"] is True


def test_missing_strict_raises(tmp_path):
    out = run_subprocess(RESOLVE_SNIPPET, tmp_path, {"HF_HUB_OFFLINE": "1"})
    assert out["is_strict"] is True
    raised = out["raised"]
    assert raised["type"] == "ScorerSnapshotMissingError"
    assert raised["hub_id"] == HUB_ID
    assert raised["revision"] == SHA
    assert raised["missing_files"] == FILES
    assert raised["is_local_entry"] is True
    assert raised["is_value_error"] is True
    assert HUB_ID in raised["message"] and SHA in raised["message"]


def test_partial_stict_raises_listing_only_missing(tmp_path):
    make_fake_snapshot(tmp_path, HUB_ID, FILES[:2])
    out = run_subprocess(RESOLVE_SNIPPET, tmp_path, {"HF_HUB_OFFLINE": "1"})
    raised = out["raised"]
    assert raised["type"] == "ScorerSnapshotMissingError"
    assert raised["missing_files"] == FILES[2:]


def test_warm_complete_strict_returns_folder(tmp_path):
    folder = make_fake_snapshot(tmp_path, HUB_ID, FILES)
    out = run_subprocess(RESOLVE_SNIPPET, tmp_path, {"HF_HUB_OFFLINE": "1"})
    assert out["folder"] == str(folder)


def test_warm_complete_online_makes_no_network_attempt(tmp_path):
    folder = make_fake_snapshot(tmp_path, HUB_ID, FILES)
    out = run_subprocess(
        GUARDED_RESOLVE_SNIPPET, tmp_path, {"HF_HUB_OFFLINE": "0"}
    )
    assert out["is_strict"] is False
    assert out["attempts"] == []
    assert out["folder"] == str(folder)


def test_cold_not_strict_downloads_at_pin_with_required_files(tmp_path):
    folder = tmp_path / ("models--" + HUB_ID.replace("/", "--")) / "snapshots" / SHA
    out = run_subprocess(COLD_SNIPPET, tmp_path, {"HF_HUB_OFFLINE": "0"})
    assert out["is_strict"] is False
    assert out["folder"] == str(folder)
    first, second = out["calls"]
    assert first["repo_id"] == HUB_ID
    assert first["revision"] == SHA
    assert first["local_files_only"] is True
    assert second["repo_id"] == HUB_ID
    assert second["revision"] == SHA
    assert second["local_files_only"] is False
    assert second["allow_patterns"] == FILES


def test_cold_not_strict_still_partial_raises(tmp_path):
    out = run_subprocess(
        COLD_SNIPPET,
        tmp_path,
        {"HF_HUB_OFFLINE": "0", "FAKE_DOWNLOAD_PARTIAL": "1"},
    )
    raised = out["raised"]
    assert raised["type"] == "ScorerSnapshotMissingError"
    assert raised["missing_files"] == FILES[1:]
