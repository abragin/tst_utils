"""Probe (S1) and acceptance harness (S5) for hub-free scorer loads.

Question answered: does each scorer model load from its local snapshot path
with no network attempt to the Hub? Task `2026-12-13-hub-free-scorer-loads`,
step S1 (this file); S5 extends the case list with the call-site cases.

Run (parent):
    python check_hub_free_loads.py [--out DIR] [--cases a,b]

Each case runs in a fresh subprocess (`sys.executable` this file
`--case NAME --mode MODE`) so no import state leaks between cases. Each load
case runs in two modes: `strict` (child env `HF_HUB_OFFLINE=1`, where
huggingface_hub makes no network call at all) and `online`
(`HF_HUB_OFFLINE=0`, `TRANSFORMERS_OFFLINE` removed -- only this mode can show
a Hub attempt). The positive control (a load *by Hub name*) runs in `online`
mode only and passes iff the guard counted at least 1 Hub attempt; its own
load result does not matter.

The guard (child, installed before any transformers import) wraps
`socket.getaddrinfo`, `socket.socket.connect` and `socket.socket.connect_ex`.
A lookup of a host containing `huggingface` or `hf.co` counts as a Hub
attempt; any other lookup, or any connect to a non-loopback inet address,
counts as an other attempt. Each attempt raises `OSError`, so the probe never
reaches the network even on a machine with internet. An audit hook on `open`
records files opened under a snapshot root as a cross-check only (safetensors
files are mmap'ed in Rust and are not seen by the hook).

The child prints one JSON line: case, mode, ok, error, hub_attempts,
other_attempts, opened. The parent prints one table line per case and mode,
writes every result to `<out>/probe.json` (default: env `TP_OUTPUT_DIR`, else
the current directory), and prints the library versions. Exit 0 iff every
executed load case is ok with 0 attempts in both modes and (when executed)
the positive control counted at least 1 Hub attempt; else exit 1.

Snapshot paths: root is env `HF_HUB_CACHE`, else
`huggingface_hub.constants.HF_HUB_CACHE`; path =
`<root>/models--<org>--<name>/snapshots/<sha>` (for a model with no org, the
folder is `models--<name>`). The pins below are the `main` shas from the task
file, except ruRoberta-large and rugpt3small, which are pinned at their
conversion-PR commits (decision 5 of the task). S5 adds the resolver cases to
this same file; the case registry (`CASES`/`CASE_ORDER`) is the extension
point.
"""

import argparse
import ipaddress
import json
import os
import socket
import subprocess
import sys

# Hub id -> pinned 40-char commit sha (task 2026-12-13-hub-free-scorer-loads,
# the cache table in "Context & Requirements"; decisions 1-5).
PINS = {
    "ai-forever/ruRoberta-large": "cc30a74bcda300cab3dacede42fd995094203403",
    "ai-forever/rugpt3small_based_on_gpt2": "0dc3542988c6f6475797ce6d019dce7cb0081e86",
    "cointegrated/rubert-tiny2": "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae",
    "bert-base-multilingual-cased": "3f076fdb1ab68d5b2880cb87a0886f315b8146f8",
    "Gherman/bert-base-NER-Russian": "fc6b2c5a2c5d7c82da7416f7fd9c055159bbb984",
    "cointegrated/LaBSE-en-ru": "cf0714e606d4af551e14ad69a7929cd6b0da7f7e",
}

POSITIVE_CONTROL_NAME = "positive_control"
DEFAULT_TIMEOUT_PER_CASE = 900


def hf_hub_cache_root():
    root = os.environ.get("HF_HUB_CACHE")
    if root:
        return root
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        return str(HF_HUB_CACHE)
    except Exception:
        return os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")


def snapshot_path(hub_id):
    sha = PINS[hub_id]
    folder = "models--" + hub_id.replace("/", "--")
    return os.path.join(hf_hub_cache_root(), folder, "snapshots", sha)


def snapshot_roots():
    return [snapshot_path(hub_id) for hub_id in PINS]


# ---------------------------------------------------------------------------
# Network guard (child only)
# ---------------------------------------------------------------------------


class NetworkGuard:
    """Counts and refuses network attempts; see the module docstring."""

    def __init__(self):
        self.hub_attempts = 0
        self.other_attempts = 0
        self._orig_getaddrinfo = socket.getaddrinfo
        self._orig_connect = socket.socket.connect
        self._orig_connect_ex = socket.socket.connect_ex

    @staticmethod
    def _classify_host(host):
        if host is None:
            return None
        if isinstance(host, bytes):
            host = os.fsdecode(host)
        text = str(host).lower()
        if "huggingface" in text or "hf.co" in text:
            return "hub"
        return "other"

    def _count_and_raise(self, kind, what):
        if kind == "hub":
            self.hub_attempts += 1
        elif kind == "other":
            self.other_attempts += 1
        else:
            return False
        raise OSError(f"probe guard refused network attempt: {what}")

    def _guarded_getaddrinfo(self, host, *args, **kwargs):
        kind = self._classify_host(host)
        if kind is not None:
            self._count_and_raise(kind, f"getaddrinfo({host!r})")
        return self._orig_getaddrinfo(host, *args, **kwargs)

    def _classify_address(self, address):
        if isinstance(address, str):
            return None  # AF_UNIX path, not an inet address
        if isinstance(address, tuple) and address:
            host = address[0]
            if isinstance(host, str):
                try:
                    ip = ipaddress.ip_address(host)
                except ValueError:
                    return self._classify_host(host)
                if ip.is_loopback:
                    return None
                return "other"
            return "other"
        return None

    def _guarded_connect(self, sock, address):
        kind = self._classify_address(address)
        if kind is not None:
            self._count_and_raise(kind, f"connect({address!r})")
        return self._orig_connect(sock, address)

    def _guarded_connect_ex(self, sock, address):
        kind = self._classify_address(address)
        if kind is not None:
            self._count_and_raise(kind, f"connect_ex({address!r})")
        return self._orig_connect_ex(sock, address)

    def install(self):
        guard = self

        def getaddrinfo(host, *args, **kwargs):
            return guard._guarded_getaddrinfo(host, *args, **kwargs)

        def connect(sock, address):
            return guard._guarded_connect(sock, address)

        def connect_ex(sock, address):
            return guard._guarded_connect_ex(sock, address)

        socket.getaddrinfo = getaddrinfo
        socket.socket.connect = connect
        socket.socket.connect_ex = connect_ex
        return self

    def restore(self):
        socket.getaddrinfo = self._orig_getaddrinfo
        socket.socket.connect = self._orig_connect
        socket.socket.connect_ex = self._orig_connect_ex


def install_audit_hook(roots, opened):
    """Record paths opened under any snapshot root (cross-check only)."""
    norm_roots = [os.path.abspath(r) for r in roots]

    def hook(event, args):
        if event != "open" or not args:
            return
        path = args[0]
        if isinstance(path, bytes):
            path = os.fsdecode(path)
        if not isinstance(path, (str, os.PathLike)):
            return
        text = os.path.abspath(os.fsdecode(os.fspath(path)))
        for root in norm_roots:
            if text == root or text.startswith(root + os.sep):
                if text not in opened:
                    opened.append(text)
                return

    sys.addaudithook(hook)


# ---------------------------------------------------------------------------
# Cases. Each copies the classes/arguments of a real call site, with the Hub
# name replaced by the snapshot path; the source line is cited per case.
# Device is CPU for all cases (the probe job is a cpu job).
# ---------------------------------------------------------------------------


def case_rugpt3small():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = snapshot_path("ai-forever/rugpt3small_based_on_gpt2")
    # tst_utils/eval/metrics/naturality.py:54 (model), :59 (tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        path, use_safetensors=True
    ).to("cpu")
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer.padding_side = "right"  # naturality.py:67


def _auto_tokenizer_and_model(hub_id):
    from transformers import AutoModel, AutoTokenizer

    path = snapshot_path(hub_id)
    AutoTokenizer.from_pretrained(path)
    AutoModel.from_pretrained(path).to("cpu").eval()


def case_ru_roberta():
    # S1 case 2 form: AutoTokenizer + AutoModel from the path (the scorer
    # load form of alignment.py's encoder, by the task's S1 description).
    _auto_tokenizer_and_model("ai-forever/ruRoberta-large")


def case_rubert_tiny2():
    _auto_tokenizer_and_model("cointegrated/rubert-tiny2")


def case_mbert():
    _auto_tokenizer_and_model("bert-base-multilingual-cased")


def case_ner_pipeline():
    from transformers import pipeline

    path = snapshot_path("Gherman/bert-base-NER-Russian")
    # tst_utils/eval/metrics/entity_consistency.py:205-210 (the `revision=`
    # argument is dropped: the path is the pinned snapshot itself).
    pipeline(
        "ner",
        model=path,
        aggregation_strategy="simple",
        device=-1,
    )


def case_labse_sentence_transformer():
    from sentence_transformers import SentenceTransformer

    path = snapshot_path("cointegrated/LaBSE-en-ru")
    # tst_utils/eval/metrics/entity_consistency.py:255-259 (the `revision=`
    # argument is dropped: the path is the pinned snapshot itself).
    SentenceTransformer(path, device="cpu")


def _simalign_case(hub_id):
    from simalign import SentenceAligner

    path = snapshot_path(hub_id)
    # tst_utils/eval/metrics/alignment.py:166-171 (AlignmentScorer) with the
    # layer argument of :514-517 (BatchedAligner; default 8). method='itermax'
    # maps to matching_methods 'i' by alignment.py:273-274.
    aligner = SentenceAligner(
        model=path,
        token_type="word",
        matching_methods="i",
        device="cpu",
        layer=8,
    )
    # alignment.py:174-179 (AlignmentScorer) / :522-527 (BatchedAligner):
    # RoBERTa-family tokenizers need add_prefix_space=True.
    tok = aligner.embed_loader.tokenizer
    if getattr(tok, "add_prefix_space", None) is False:
        from transformers import AutoTokenizer

        aligner.embed_loader.tokenizer = AutoTokenizer.from_pretrained(
            path, add_prefix_space=True
        )
    # alignment.py:180-187: clamp the requested layer to the model depth
    # (rubert-tiny2 has 3 hidden layers; without this the align step fails).
    n_hidden = aligner.embed_loader.emb_model.config.num_hidden_layers
    if aligner.embed_loader.layer > n_hidden:
        aligner.embed_loader.layer = n_hidden
    result = aligner.get_word_aligns(
        ["Маша", "читает", "книгу", "дома"],
        ["Маша", "дома", "читает", "книгу"],
    )
    if not result:
        raise RuntimeError("SentenceAligner returned an empty alignment")


def case_simalign_ru_roberta():
    _simalign_case("ai-forever/ruRoberta-large")


def case_simalign_rubert_tiny2():
    _simalign_case("cointegrated/rubert-tiny2")


def case_simalign_mbert():
    _simalign_case("bert-base-multilingual-cased")


def case_bert_score_mbert():
    import bert_score

    path = snapshot_path("bert-base-multilingual-cased")
    cands = [
        "Маша читает книгу дома.",
        "Он пошёл в магазин за хлебом.",
    ]
    refs = [
        "Маша дома читает книгу.",
        "Он сходил в магазин за хлебом.",
    ]
    # tst_utils/eval/metrics/meaning.py:131 loads mBERT by name inside
    # bert_score.score(lang='ru'); the by-path form (task S1 / decision on
    # bert_score options) is model_type=<path>, num_layers=9,
    # use_fast_tokenizer=False.
    bert_score.score(
        cands,
        refs,
        model_type=path,
        num_layers=9,
        use_fast_tokenizer=False,
        device="cpu",
        verbose=False,
    )


def case_positive_control():
    from transformers import AutoTokenizer

    # By Hub NAME on purpose: this case must make the guard count at least 1
    # Hub attempt. transformers 4.57.3 mechanism 2 (_patch_mistral_regex)
    # calls model_info for a by-name load of a large-vocabulary fast
    # tokenizer (task file, "Context & Requirements").
    AutoTokenizer.from_pretrained("bert-base-multilingual-cased")


CASES = {
    "rugpt3small": case_rugpt3small,
    "ru_roberta": case_ru_roberta,
    "rubert_tiny2": case_rubert_tiny2,
    "mbert": case_mbert,
    "ner_pipeline": case_ner_pipeline,
    "labse_sentence_transformer": case_labse_sentence_transformer,
    "simalign_ru_roberta": case_simalign_ru_roberta,
    "simalign_rubert_tiny2": case_simalign_rubert_tiny2,
    "simalign_mbert": case_simalign_mbert,
    "bert_score_mbert": case_bert_score_mbert,
    POSITIVE_CONTROL_NAME: case_positive_control,
}

CASE_ORDER = list(CASES.keys())


# ---------------------------------------------------------------------------
# Child entry point
# ---------------------------------------------------------------------------


def run_child(case_name, mode):
    guard = NetworkGuard()
    guard.install()  # before any import of transformers (case functions import lazily)
    opened = []
    install_audit_hook(snapshot_roots(), opened)
    ok = False
    error = None
    try:
        CASES[case_name]()
        ok = True
    except Exception as exc:  # the probe reports the load failure, it does not hide it
        error = {"type": type(exc).__name__, "message": str(exc)}
    result = {
        "case": case_name,
        "mode": mode,
        "ok": ok,
        "error": error,
        "hub_attempts": guard.hub_attempts,
        "other_attempts": guard.other_attempts,
        "opened": opened,
    }
    print(json.dumps(result), flush=True)
    return 0


# ---------------------------------------------------------------------------
# Parent
# ---------------------------------------------------------------------------


def library_versions():
    import importlib
    import importlib.metadata

    wanted = [
        ("transformers", ["transformers"], ["transformers"]),
        ("huggingface_hub", ["huggingface_hub"], ["huggingface_hub"]),
        ("simalign", ["simalign"], ["simalign"]),
        ("bert_score", ["bert-score", "bert_score"], ["bert_score"]),
        (
            "sentence_transformers",
            ["sentence-transformers", "sentence_transformers"],
            ["sentence_transformers"],
        ),
        ("torch", ["torch"], ["torch"]),
    ]
    versions = {}
    for label, dists, modules in wanted:
        version = None
        for dist in dists:
            try:
                version = importlib.metadata.version(dist)
                break
            except importlib.metadata.PackageNotFoundError:
                continue
        if version is None:
            for module_name in modules:
                try:
                    module = importlib.import_module(module_name)
                    version = getattr(module, "__version__", "unknown")
                    break
                except Exception:
                    continue
        versions[label] = version if version is not None else "not installed"
    return versions


def parse_child_json(stdout):
    for line in reversed((stdout or "").splitlines()):
        text = line.strip()
        if not text.startswith("{"):
            continue
        try:
            obj = json.loads(text)
        except ValueError:
            continue
        if isinstance(obj, dict) and "case" in obj:
            return obj
    return None


def run_one(case_name, mode, timeout):
    env = os.environ.copy()
    if mode == "strict":
        env["HF_HUB_OFFLINE"] = "1"
    else:  # online
        env["HF_HUB_OFFLINE"] = "0"
        env.pop("TRANSFORMERS_OFFLINE", None)
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--case",
        case_name,
        "--mode",
        mode,
    ]
    try:
        proc = subprocess.run(
            cmd, env=env, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "case": case_name,
            "mode": mode,
            "ok": False,
            "error": {
                "type": "TimeoutExpired",
                "message": f"child exceeded {timeout} s",
            },
            "hub_attempts": None,
            "other_attempts": None,
            "opened": [],
            "returncode": None,
            "stderr_tail": ((exc.stderr or b"").decode("utf-8", "replace"))[-2000:]
            if isinstance(exc.stderr, (bytes, bytearray))
            else str(exc.stderr or "")[-2000:],
        }
    result = parse_child_json(proc.stdout)
    if result is None:
        result = {
            "case": case_name,
            "mode": mode,
            "ok": False,
            "error": {
                "type": "ChildNoJson",
                "message": f"child printed no JSON line (returncode {proc.returncode})",
            },
            "hub_attempts": None,
            "other_attempts": None,
            "opened": [],
        }
    result["returncode"] = proc.returncode
    if proc.stderr:
        result["stderr_tail"] = proc.stderr[-2000:]
    return result


def verdict_for(result):
    if result.get("case") == POSITIVE_CONTROL_NAME:
        hub = result.get("hub_attempts")
        return isinstance(hub, int) and hub >= 1
    return (
        result.get("ok") is True
        and result.get("hub_attempts") == 0
        and result.get("other_attempts") == 0
    )


def fmt_attempts(value):
    return "?" if value is None else str(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default=None, help="child mode: run one case")
    parser.add_argument(
        "--mode", choices=["strict", "online"], default=None, help="child mode"
    )
    parser.add_argument(
        "--cases",
        default=None,
        help="comma-separated subset of cases to run (parent mode)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="output dir for probe.json (default: env TP_OUTPUT_DIR, else cwd)",
    )
    parser.add_argument(
        "--timeout-per-case",
        type=int,
        default=DEFAULT_TIMEOUT_PER_CASE,
        help="per-case subprocess timeout in seconds",
    )
    args = parser.parse_args(argv)

    if args.case is not None:
        if args.mode is None:
            parser.error("--mode is required with --case")
        if args.case not in CASES:
            parser.error(f"unknown case {args.case!r}; known: {', '.join(CASE_ORDER)}")
        return run_child(args.case, args.mode)

    if args.cases:
        selected = [name.strip() for name in args.cases.split(",") if name.strip()]
        unknown = [name for name in selected if name not in CASES]
        if unknown:
            parser.error(
                f"unknown case(s) {unknown}; known: {', '.join(CASE_ORDER)}"
            )
    else:
        selected = list(CASE_ORDER)

    jobs = []
    for name in selected:
        modes = ["online"] if name == POSITIVE_CONTROL_NAME else ["strict", "online"]
        for mode in modes:
            jobs.append((name, mode))

    print(f"{'case':28s} {'mode':7s} {'ok':5s} {'hub':>4s} {'other':>6s} {'verdict':7s} error")
    results = []
    all_pass = True
    for name, mode in jobs:
        result = run_one(name, mode, args.timeout_per_case)
        passed = verdict_for(result)
        result["verdict"] = "PASS" if passed else "FAIL"
        all_pass = all_pass and passed
        results.append(result)
        error = result.get("error")
        error_text = "" if not error else f"{error.get('type')}: {error.get('message')}"
        print(
            f"{name:28s} {mode:7s} {str(result.get('ok')):5s} "
            f"{fmt_attempts(result.get('hub_attempts')):>4s} "
            f"{fmt_attempts(result.get('other_attempts')):>6s} "
            f"{result['verdict']:7s} {error_text}"
        )

    out_dir = args.out or os.environ.get("TP_OUTPUT_DIR") or os.getcwd()
    os.makedirs(out_dir, exist_ok=True)
    probe_path = os.path.join(out_dir, "probe.json")
    with open(probe_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(f"wrote {probe_path}")

    versions = library_versions()
    for label in (
        "transformers",
        "huggingface_hub",
        "simalign",
        "bert_score",
        "sentence_transformers",
        "torch",
    ):
        print(f"{label} {versions[label]}")

    if POSITIVE_CONTROL_NAME not in selected:
        print("note: positive control not run (--cases subset); verdict covers executed cases only")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
