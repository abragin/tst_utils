"""Resolve a scorer model to its local snapshot folder, with no Hub call
when the cache already holds the pinned snapshot.

Task `2026-12-13-hub-free-scorer-loads`, S2 (decisions 2-5):

- The registry is `SCORER_SNAPSHOTS` in `tst_utils/eval/model_names.py`:
  one entry per scorer model with its Hub id, pinned 40-char commit sha and
  the required files of that commit. The required files are the Hub list at
  the pin minus the root-level denies of decision 5 (`pytorch_model.bin`,
  `*.msgpack`, `*.h5`, `README.md`, `.gitattributes`), with one per-entry
  exclusion (S2 finding, 2026-12-15): rubert-tiny2 also drops `.gitignore`,
  `1_Pooling/config.json`, `modules.json`, `sentence_bert_config.json` and
  `tinybert-ru-labse-adapter-v2.pt` -- sentence-transformers files and a git
  file that no in-scope load reads.
- Cache first, on every machine: `resolve_snapshot` calls
  `snapshot_download(..., local_files_only=True)` at the pin and checks that
  every required file exists under the returned folder (`snapshot_download`
  with `local_files_only=True` returns a partial snapshot with no error, so
  the check is load-bearing). A complete snapshot loads by path with no Hub
  call.
- Strict mode is `huggingface_hub.constants.HF_HUB_OFFLINE` (parsed at
  import, so it is set wherever `huggingface_hub` runs offline -- every
  `internet=0` job container and the agent VM) OR the explicit environment
  variable `TP_REQUIRE_CACHED_MODELS`. The variable can only turn strict
  mode on: `TP_REQUIRE_CACHED_MODELS=0` with `HF_HUB_OFFLINE=1` is strict.
- Strict and missing/partial: raise `ScorerSnapshotMissingError`. Not
  strict: download at the pin with `allow_patterns` equal to the required
  files, check again, and raise the same error if still partial.

An unknown model name at a resolver call raises `ValueError` naming the
registry; there is no silent load by name.
"""

import os

from huggingface_hub import constants, snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

from tst_utils.eval.model_names import SCORER_SNAPSHOTS

_TRUTHY = {"1", "true", "yes", "on"}


def is_strict() -> bool:
    """True when a missing/partial snapshot must raise instead of download.

    `huggingface_hub.constants.HF_HUB_OFFLINE` is parsed at import time, so
    this reads as the mode the process started in; tests that change it run
    in a fresh subprocess. `TP_REQUIRE_CACHED_MODELS` is read at call time
    and can only turn strict mode on.
    """
    if constants.HF_HUB_OFFLINE:
        return True
    value = os.environ.get("TP_REQUIRE_CACHED_MODELS", "")
    return value.strip().lower() in _TRUTHY


class ScorerSnapshotMissingError(LocalEntryNotFoundError):
    """A pinned scorer snapshot is missing or partial in the local cache.

    `LocalEntryNotFoundError` is also a `ValueError` (it inherits from
    `FileNotFoundError`/`OSError` and `ValueError`), so this error is a
    `ValueError` as well. The message names the hub id, the revision and
    the missing files; the same three are kept as attributes.
    """

    def __init__(self, hub_id, revision, missing_files):
        self.hub_id = hub_id
        self.revision = revision
        self.missing_files = list(missing_files)
        super().__init__(
            f"Scorer snapshot for {hub_id!r} at revision {revision} is "
            f"missing or incomplete in the local cache; missing files: "
            f"{', '.join(self.missing_files)}"
        )


def _missing_files(folder, files):
    if folder is None:
        return list(files)
    return [
        name for name in files if not os.path.isfile(os.path.join(folder, name))
    ]


def resolve_snapshot(hub_id: str) -> str:
    """Return the local snapshot folder of a registered scorer model.

    Raises `ValueError` for a hub id that is not in the registry, and
    `ScorerSnapshotMissingError` when the snapshot is missing or partial
    (in strict mode immediately; otherwise after a download at the pin
    that still leaves it partial).
    """
    entry = SCORER_SNAPSHOTS.get(hub_id)
    if entry is None:
        raise ValueError(
            f"Unknown scorer model {hub_id!r}: not in the SCORER_SNAPSHOTS "
            f"registry (tst_utils/eval/model_names.py); registered models: "
            f"{', '.join(sorted(SCORER_SNAPSHOTS))}"
        )
    revision = entry["revision"]
    files = entry["files"]

    try:
        folder = snapshot_download(
            hub_id, revision=revision, local_files_only=True
        )
    except LocalEntryNotFoundError:
        folder = None
    missing = _missing_files(folder, files)
    if not missing:
        return folder

    if is_strict():
        raise ScorerSnapshotMissingError(hub_id, revision, missing)

    folder = snapshot_download(
        hub_id, revision=revision, allow_patterns=list(files)
    )
    missing = _missing_files(folder, files)
    if missing:
        raise ScorerSnapshotMissingError(hub_id, revision, missing)
    return folder
