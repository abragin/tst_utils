"""One-time online check of the scorer snapshot registry (task S2).

For every entry of `SCORER_SNAPSHOTS` (`tst_utils/eval/model_names.py`),
fetch the Hub file list at the pinned revision (`list_repo_tree`,
metadata only, no download) and check that every required file of the
entry exists in it. This is a script, not a pytest file: it runs once at
S2 (and again after a library upgrade or a pin change).

Exit 0 iff every required (sha, file) pair exists on the Hub; else 1.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from huggingface_hub import HfApi
from huggingface_hub.hf_api import RepoFile

from tst_utils.eval.model_names import SCORER_SNAPSHOTS


def hub_files(api, hub_id, revision):
    entries = api.list_repo_tree(hub_id, revision=revision, recursive=True)
    return {entry.path for entry in entries if isinstance(entry, RepoFile)}


def main():
    api = HfApi()
    all_ok = True
    for hub_id, entry in SCORER_SNAPSHOTS.items():
        revision = entry["revision"]
        files = entry["files"]
        on_hub = hub_files(api, hub_id, revision)
        missing = [name for name in files if name not in on_hub]
        status = "OK" if not missing else "MISSING"
        all_ok = all_ok and not missing
        print(
            f"{status} {hub_id} @{revision[:12]}... "
            f"required={len(files)} missing={len(missing)}"
        )
        for name in missing:
            print(f"  missing on Hub: {name}")
    print("registry check PASSED" if all_ok else "registry check FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
