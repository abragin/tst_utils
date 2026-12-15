"""
Meaning preservation: LaBSE cosine similarity, BERTScore F1 and a length penalty.

Model revisions
---------------
Both loads are pinned through the snapshot registry (task
2026-12-13-hub-free-scorer-loads, reversing the unpinned-load decision of
2026-10-06). The LaBSE loads in calc_labse_embeddings read the resolver path of
LABSE_MODEL_NAME, so the pinned snapshot in SCORER_SNAPSHOTS (the registry
revision LABSE_REVISION is derived from) is the commit they load.

The BERTScore path loads mBERT by path too. b_score calls
bert_score.score(..., model_type=<mBERT snapshot path>, num_layers=9,
use_fast_tokenizer=False) instead of lang='ru': bert_score.score takes no
revision parameter, and its lang2model table has no path key, so the layer
must be given explicitly. The form is the same load the lang='ru' form made:
lang2model['ru'] resolves bert-base-multilingual-cased (the table's
defaultdict fallback), model2layers gives layer 9 for it, and the tokenizer
loads slow (use_fast_tokenizer defaults to False). The assert that "t5" is not
in the path guards the library's t5 branch, which is keyed on that substring
of model_type.

The snapshot registry pins the model; the bert_score library version pins the
computation (the layer table and the tokenizer default above are library
behaviour, so they hold only at the recorded version). That version is recorded
in docs/environment_pip.txt and checked by tools/check_tallin_drift.sh. Read it
with importlib.metadata.version('bert-score') and never with
bert_score.__version__: on tallin the metadata reports 0.3.13 and the attribute
reports 0.3.12, so the attribute lags the installed distribution.
"""

from datasets import Dataset
import numpy as np
import pandas as pd
import bert_score
from tst_utils.eval.local_snapshots import resolve_snapshot
from tst_utils.eval.model_names import LABSE_MODEL_NAME
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding, AutoModel


LABSE_MIN = 0.2
LABSE_MAX = 1
BERT_SCORE_MIN = 0.45
BERT_SCORE_MAX = 1

def min_max_labse(x):
    norm_score = (x - LABSE_MIN) / (LABSE_MAX - LABSE_MIN)
    return np.clip(norm_score, 0,1)

def min_max_bert_score(x):
    norm_score = (x - BERT_SCORE_MIN) / (BERT_SCORE_MAX - BERT_SCORE_MIN)
    return np.clip(norm_score, 0,1)

def labse_embeddings(texts, labse_model, labse_tokenizer, batch_size=16):
    dataset = Dataset.from_dict({'text': texts})
    tok_func_labse = lambda x: labse_tokenizer(x["text"], truncation=True, max_length=512)
    data_collator_labse = DataCollatorWithPadding(
        tokenizer=labse_tokenizer
    )
    tok_ds = dataset.map(
        tok_func_labse, batched=True, remove_columns=('text',))
    dataloader = DataLoader(
        tok_ds, batch_size = batch_size,
        collate_fn = data_collator_labse
    )
    embeddings = []

    with torch.no_grad():
        for batch in dataloader:
            # Move the batch to the same device as the model
            batch = {k: v.to(labse_model.device) for k, v in batch.items()}
            # Perform inference
            outputs = labse_model(**batch)
            ems = F.normalize(outputs.pooler_output)
            # Store probabilities
            embeddings.extend(ems)
    return embeddings

def calc_labse_embeddings(texts):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    labse_path = resolve_snapshot(LABSE_MODEL_NAME)
    model = AutoModel.from_pretrained(labse_path).to(device)
    tokenizer = AutoTokenizer.from_pretrained(labse_path)
    model.eval()
    return labse_embeddings(texts, model, tokenizer)

def labse_scores_from_embs(text_labse_embs, style_text_labse_embs):
    scores = []
    for a, b in zip(text_labse_embs, style_text_labse_embs):
        # Convert both inputs to CPU tensors safely
        if not isinstance(a, torch.Tensor):
            a = torch.as_tensor(a)
        if not isinstance(b, torch.Tensor):
            b = torch.as_tensor(b)

        # Move to CPU
        a = a.cpu()
        b = b.cpu()

        # Compute dot product
        score = torch.dot(a, b).item()
        scores.append(score)

    return np.array(scores)

def length_ratio(texts, styled_texts):
    """
    Compute symmetric length ratio between pairs of texts:
    ratio = min(len_in, len_out) / max(len_in, len_out)

    Works with lists or pandas Series of strings.
    Returns a numpy array of ratios in [0, 1].
    """
    # Convert to pandas Series for consistent vectorization
    s1 = pd.Series(texts, dtype=str)
    s2 = pd.Series(styled_texts, dtype=str)

    len_in = s1.str.len()
    len_out = s2.str.len()

    # Avoid division by zero
    ratio = np.where(
        (len_in + len_out) == 0,
        0.0,
        np.minimum(len_in, len_out) / np.maximum(len_in, len_out)
    )
    return ratio

def sin_penalty(x):
    return 0.5 - 0.5 * np.cos(np.pi * x)

def length_penalty(texts, styled_texts):
    return sin_penalty(
        length_ratio(texts, styled_texts)
    )

def b_score(texts, styled_texts):
    """Compute BERTScore F1 for given text pairs."""
    # The lang='ru' form resolved bert-base-multilingual-cased at layer 9 with
    # the slow tokenizer inside the library (see the module docstring); the
    # by-path form below is that same load, pinned. bert_score branches on
    # "t5" in model_type, hence the assert.
    model_path = resolve_snapshot("bert-base-multilingual-cased")
    assert "t5" not in model_path
    P, R, F1 = bert_score.score(
        list(texts), list(styled_texts),
        model_type=model_path, num_layers=9, use_fast_tokenizer=False,
        verbose=False,
    )
    raw_score = F1.numpy()
    return raw_score

def meaning_score(bs_raw: np.ndarray, ls_raw: np.ndarray, length_penalties: np.ndarray) -> np.ndarray:
    """Combine BERTScore and LaBSE score using min-max normalization & geometric mean."""
    return length_penalties * np.sqrt(
        min_max_bert_score(bs_raw) *
        min_max_labse(ls_raw)
    )
