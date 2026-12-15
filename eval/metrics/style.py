import hashlib
import os
from dataclasses import dataclass, field

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from sentence_transformers import SentenceTransformer
from tst_utils.eval.data.style_store import measure_normalization, style_text_key
from tst_utils.eval import model_names
from tst_utils.eval.local_snapshots import (
    ScorerSnapshotMissingError,
    is_strict,
)
from tst_utils.eval.style_encoder_registry import (
    get_encoder,
    get_excluded_filenames,
)
import numpy as np


class StyleEncoderIntegrityError(RuntimeError):
    """A style encoder snapshot differs from its registry entry."""


_snapshot_hash_cache = {}


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_snapshot_hashes(directory, expected_file_sha256, excluded_filenames):
    """Check every file of `directory` against `expected_file_sha256`.

    Args:
        directory: the snapshot directory to check.
        expected_file_sha256: map from relative path (POSIX) to sha256,
            from the encoder registry.
        excluded_filenames: basenames that are never hashed (README.md,
            .gitattributes).

    Returns:
        dict: the computed map from relative path to sha256.

    Raises:
        StyleEncoderIntegrityError: naming the file, if a hash differs,
            a registered file is missing, or a file is present that is
            neither registered nor excluded.

    The computed hashes are cached once per process per realpath of the
    directory (0.36 s for the 713 MB weights on tallin, measured 2026-10-08), and compared
    against the expected dict on every call, so a changed registry
    value still raises after an earlier good load.
    """
    real_directory = os.path.realpath(directory)
    computed = _snapshot_hash_cache.get(real_directory)
    if computed is None:
        computed = {}
        for root, _, filenames in os.walk(real_directory, followlinks=True):
            for name in filenames:
                path = os.path.join(root, name)
                relative = os.path.relpath(path, real_directory)
                computed[relative] = _sha256_file(os.path.realpath(path))
        _snapshot_hash_cache[real_directory] = computed
    for relative, expected in expected_file_sha256.items():
        if relative not in computed:
            raise StyleEncoderIntegrityError(
                f"registered file missing from snapshot: {relative}"
            )
        if computed[relative] != expected:
            raise StyleEncoderIntegrityError(
                f"hash mismatch for snapshot file: {relative}"
            )
    for relative in computed:
        if (
            relative not in expected_file_sha256
            and os.path.basename(relative) not in excluded_filenames
        ):
            raise StyleEncoderIntegrityError(
                f"unregistered file in snapshot: {relative}"
            )
    return dict(computed)


def _missing_registered_files(snapshot_path, entry):
    if snapshot_path is None:
        return list(entry["file_sha256"])
    return [
        name
        for name in entry["file_sha256"]
        if not os.path.isfile(os.path.join(snapshot_path, name))
    ]


def _resolve_style_snapshot(entry):
    """Local snapshot folder of a style encoder entry (decision 8).

    Presence first: a cache-only snapshot_download, then every file of the
    entry's file_sha256 must be present (a partial folder returns from
    snapshot_download with no error, so the check is load-bearing). Missing
    or partial: strict mode raises ScorerSnapshotMissingError naming the
    encoder hub id, the revision and the missing files; otherwise the
    snapshot downloads at the revision as before and the presence check
    runs again. Hash verification is the caller's next step in both cases.
    """
    hub_id = entry["hub_id"]
    revision = entry["revision"]
    try:
        snapshot_path = snapshot_download(
            hub_id, revision=revision, local_files_only=True
        )
    except LocalEntryNotFoundError:
        snapshot_path = None
    missing = _missing_registered_files(snapshot_path, entry)
    if not missing:
        return snapshot_path
    if is_strict():
        raise ScorerSnapshotMissingError(hub_id, revision, missing)
    snapshot_path = snapshot_download(hub_id, revision=revision)
    missing = _missing_registered_files(snapshot_path, entry)
    if missing:
        raise ScorerSnapshotMissingError(hub_id, revision, missing)
    return snapshot_path


def load_style_encoder(key):
    """Load the style encoder registered under `key`, checked on load.

    Resolves the Hub snapshot first (presence check, then strict-or-download;
    see `_resolve_style_snapshot`), checks every file of that directory
    against the registry entry, and loads the model from that path, so
    the bytes it checks are the bytes it loads. A partial snapshot does not
    show as a changed snapshot: it raises ScorerSnapshotMissingError in
    strict mode before any hash is computed, while a complete and changed
    snapshot still raises StyleEncoderIntegrityError below.

    Raises:
        NotImplementedError: for a `local_only` entry, naming the machine
            that holds the bytes.
        ScorerSnapshotMissingError: in strict mode, if the snapshot is
            missing or partial (or still partial after a download).
        StyleEncoderIntegrityError: if the (complete) snapshot differs
            from the entry.
    """
    entry = get_encoder(key)
    if "local_only" in entry:
        raise NotImplementedError(
            f"load not implemented for style encoder {key!r}; "
            f"the bytes live on {entry['local_only']}"
        )
    snapshot_path = _resolve_style_snapshot(entry)
    check_snapshot_hashes(
        snapshot_path, entry["file_sha256"], get_excluded_filenames()
    )
    # An explicit False removes the spurious Mistral-regex warning that
    # transformers 4.57.3 prints for a config written by 4.57.3 (base_v2),
    # and applies no correction; never True
    # (docs/issues/resolved/spurious-mistral-regex-warning.md, task 5.2).
    return SentenceTransformer(snapshot_path,
                               tokenizer_kwargs={"fix_mistral_regex": False})


@dataclass(frozen=True)
class EncodedStyle:
    """Vectors fresh from an encoder, with the label that describes them.

    ``text_keys`` holds one :func:`style_text_key` per input row, in input
    order, computed from the exact strings the encoder received. A writer
    can compare it against the texts it is handed, so the key stays bound
    to the text that was actually encoded (review F3). It is a tuple so the
    dataclass stays hashable and the ordering is explicit.
    """

    embeddings: np.ndarray
    label: dict = field(default_factory=dict)
    text_keys: tuple = ()


def encode_style(texts, encoder_key, *, normalize):
    """Encode `texts` and return the vectors together with their label.

    The encoder key in the label always comes from the call that encoded,
    never from a key the caller types: this is the only way to obtain a
    label for new vectors.

    There is no `max_seq_length` field: `encode_style` takes no such
    argument, so it never differs from the model config.

    Args:
        texts: iterable of strings to encode.
        encoder_key: the registry key to load through `load_style_encoder`.
        normalize: REQUIRED keyword, same contract as
            `calc_style_embeddings`.

    Returns:
        EncodedStyle: `embeddings` of shape (n, dim), `label` with
            `encoder_key`, `file_sha256` (copied from the registry entry),
            `dim`, `n_rows`, and the `normalization`, `norm_min`,
            `norm_max` measured on the embeddings, and `text_keys`, one
            `style_text_key(text)` per input row in input order.
    """
    entry = get_encoder(encoder_key)
    model = load_style_encoder(encoder_key)
    texts = list(texts)
    embeddings = np.asarray(
        model.encode(
            texts,
            show_progress_bar=True,
            normalize_embeddings=normalize,
        )
    )
    label = {
        "encoder_key": encoder_key,
        "file_sha256": dict(entry["file_sha256"]),
        "dim": int(embeddings.shape[1]),
        "n_rows": int(embeddings.shape[0]),
    }
    label.update(measure_normalization(embeddings))
    text_keys = tuple(style_text_key(text) for text in texts)
    return EncodedStyle(embeddings=embeddings, label=label,
                        text_keys=text_keys)


_historical_pin_warning = {"shown": False}


def _warn_historical_pin_once(key):
    """Warn once per process when the pin is not base_v1 (host ruling P11
    of task 5.2). The supported paths encode through `encode_style` with an
    explicit evaluation encoder, so only a historical caller sees this."""
    if key == "base_v1" or _historical_pin_warning["shown"]:
        return
    _historical_pin_warning["shown"] = True
    import warnings
    from tst_utils.eval.data.style_store import StyleProvenanceWarning
    warnings.warn(
        f"calc_style_embeddings encodes with the pin {key!r}, not base_v1: "
        "a historical caller that mixes these vectors with base_v1 vectors "
        "compares two encoders; use encode_style with an explicit key",
        StyleProvenanceWarning, stacklevel=3)


def calc_style_embeddings(texts, *, normalize):
    """Encode `texts` with the project style encoder.

    Args:
        texts: iterable of strings to encode.
        normalize: REQUIRED keyword. If True, output vectors are L2-normalized
            to unit norm (delegated to SentenceTransformer's
            ``normalize_embeddings``). If False, raw encoder outputs are
            returned (typically norm ~15 for ``abragin/ruBert-style-base``).

    Returns:
        list[np.ndarray]: one 1D embedding per input text. List-of-arrays is
        preserved (rather than a 2D ndarray) so that the result can be assigned
        directly to a pandas Series column.

    Notes:
        - Folder-14 TinyStyler expects unit-norm style inputs; pre-folder-14
          checkpoints expect unnormalized (~15). Pick `normalize` accordingly.
        - The eval-side similarity metrics (`sim_measure`, `away`, `towards`)
          are scale-invariant (angular), so `normalize=False` is correct for
          evaluation pipelines that consume `author_styles.npz` (unnormalized).
    """
    key = model_names.style_encoder_key()
    _warn_historical_pin_once(key)
    model = load_style_encoder(key)
    return [
        e for e in model.encode(
            list(texts),
            show_progress_bar=True,
            normalize_embeddings=normalize,
        )
    ]

def angular_sim_05_1(u,v):
    """Angular similarity on the [0.5, 1] scale.

    The formula is ((1 - arccos(cos)/pi) + 1) / 2, where cos is the
    cosine of the angle between `u` and `v`. The range is [0.5, 1]:
    identical vectors give 1.0, orthogonal vectors 0.75, and opposite
    vectors 0.5, so 0.75 means orthogonal.

    AWAY, TOWARDS and `style_score` do not depend on this scale. On a
    [0, 1] scale, `sim_c` and every difference of this measure double,
    and `away` and `towards` are ratios of such terms, so the factor
    cancels; `style_score` is `sqrt(away * towards)`
    (`tst_utils/eval/performance/scoring.py:74`). Only a threshold on
    the value itself depends on the scale, for example
    `SIM_MEASURE_UB = 0.92` in `tst_utils/styled_pph_gen.py`. The measure
    uses only the angle, so the norm of `u` and `v` does not matter.
    """
    ac_inp = np.dot(u,v)/(np.linalg.norm(u) * np.linalg.norm(v))
    sim = 1 - np.arccos(np.clip(ac_inp, -1, 1))/np.pi
    return (sim + 1)/2

# 30 code files import the old name; it stays the same object.
sim_measure = angular_sim_05_1

def sim_c(u, v):
    return (1 - sim_measure(u,v))

def away(source, current, target):
    """
    Measures how much the current text has moved away from the source
    relative to the distance between source and target styles.
    """
    s_c_ts = sim_c(target, source)
    return min(sim_c(current, source), s_c_ts)/s_c_ts

def towards(source, current, target):
    return max(
        sim_measure(current, target) - sim_measure(source, target), 0
    )/sim_c(target, source)

def unit_view(vector):
    """The unit view of a stored target vector, in its stored dtype.

    The one normalization of requirement 4 of task 5.2: the scoring
    consumer derives it from the labelled object's stored values and never
    writes it back."""
    return vector / np.linalg.norm(vector)


def add_away_towards(df, author_styles=None, *, key_column=None,
                     source_vectors=None):
    """Add the `away` and `towards` columns to `df`.

    Labelled route (task 5.2): `author_styles` is a `LabelledStyleVectors`
    and `key_column` names the column whose value selects each row's
    target (`target_style` on the text path, `target_style_key` on the emb
    path). The target is the unit view of the stored vector. When
    `source_vectors` is given, it holds the source vector of each row, in
    row order, and the `text_style_emb` cells are not read.

    Historical route: a bare dict keyed by `target_style`, or None to read
    `row.target_style_emb`; kept for the frozen direct callers
    (`15 metrics exploration/step6_eval.py`, `step6b_eval_long.py`).
    """
    from tst_utils.eval.data.style_store import LabelledStyleVectors
    labelled = isinstance(author_styles, LabelledStyleVectors)
    if labelled:
        if key_column is None:
            raise ValueError("a labelled target source needs key_column")
        keys = df[key_column].tolist()
        unknown = sorted({str(k) for k in keys if k not in author_styles})
        if unknown:
            raise KeyError(f"unknown target style keys {unknown}; known: "
                           f"{list(author_styles.keys)}")
        units = {k: unit_view(author_styles.vector(k)) for k in set(keys)}
    if source_vectors is not None and len(source_vectors) != len(df):
        raise ValueError(f"{len(source_vectors)} source vectors for "
                         f"{len(df)} rows")
    away_val = []
    towards_val = []
    for position, (_, row) in enumerate(df.iterrows()):
        source = (row.text_style_emb if source_vectors is None
                  else source_vectors[position])
        current = row.styled_text_style_emb
        if labelled:
            target = units[row[key_column]]
        else:
            target = (author_styles[row.target_style] if author_styles
                      else row.target_style_emb)
        away_val.append(away(source, current, target))
        towards_val.append(towards(source, current, target))
    df['away'] = away_val
    df['towards'] = towards_val
