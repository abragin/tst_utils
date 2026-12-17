"""
Naturality: mean per-token cross-entropy loss from rugpt3small.

Model revision — pinned through the snapshot registry
-----------------------------------------------------
calculate_perplexity loads rugpt3small from resolve_snapshot(PERPL_MODEL_NAME):
the pinned local snapshot of ai-forever/rugpt3small_based_on_gpt2 at
0dc3542988c6f6475797ce6d019dce7cb0081e86 (refs/pr/6, the registry pin in
tst_utils/eval/model_names.py). That commit is one complete snapshot -- config,
the four tokenizer files and model.safetensors -- so the config, the tokenizer
and the weights all come from the same commit, with no Hub call when the cache
holds it (strict mode raises when it is missing or partial; otherwise
resolve_snapshot downloads at the pin first). A load from a local folder never
reaches transformers' conversion-PR lookup, which the old unpinned by-name load
triggered because main has no safetensors file.

This reverses the unpinned-load decision of 2026-10-06 (task
2026-12-13-hub-free-scorer-loads; the history and the two-commit load
measurement are in docs/tasks/complete/2026-10-03-pin-scorer-model-revisions/,
goal-context section 5). At that time no single cached commit held both the
tokenizer files and a
safetensors file, so the unpinned load mixed config and tokenizer from
a9307e696c... (refs/main) with weights from 0dc35429.... The pin now names the
second commit directly, complete, and test_naturality.py asserts the loaded
config's _commit_hash is the pin.
"""

from tst_utils.eval.local_snapshots import resolve_snapshot
from tst_utils.eval.model_names import PERPL_MODEL_NAME
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


def calculate_perplexity(model_output, aggregate=False, sep='\n', batch_size=32):
    """Compute average per-token CE loss for each text using rugpt3small.

    Returns (likelihoods, weights) where likelihoods[i] is mean CE loss for text i
    and weights[i] is the token count. If aggregate=True returns a single
    weighted-average CE loss over the full list.
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # A load on each call, on purpose: the caller frees the GPU after each
    # scoring step (scoring._free_gpu) for the 8 GB card of tallin. A
    # per-process cache was dropped on 2026-12-17: docs/evaluation.md, the
    # paragraph on _free_gpu.
    model_path = resolve_snapshot(PERPL_MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        use_safetensors=True,
    ).to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    # rugpt3small's tokenizer defaults to padding_side='left'. With left padding and
    # no position_ids, GPT2 assigns real tokens position ids that include the per-batch
    # pad offset, shifting their positional embeddings -> per-text CE becomes
    # batch-composition dependent (up to ~7.6 CE units; see
    # docs/issues/resolved/calculate-perplexity-left-pad-batch-dependence.md). Right padding
    # keeps real tokens at positions 0..n-1 and out of causal attention's view of the
    # pads, making CE batch-invariant (verified: max |bs1-bs8| = 2e-6).
    tokenizer.padding_side = 'right'

    texts = [f'{sep}{t}{sep}' for t in model_output]

    lls = []
    ws = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors='pt', truncation=True,
                        max_length=512, padding=True).to(model.device)
        with torch.no_grad():
            out = model(**enc, labels=enc['input_ids'])
            shift_logits = out.logits[..., :-1, :].contiguous()
            shift_labels = enc['input_ids'][..., 1:].contiguous()
            loss_fn = torch.nn.CrossEntropyLoss(
                reduction='none', ignore_index=tokenizer.pad_token_id
            )
            token_losses = loss_fn(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            ).view(shift_labels.size())
            attn = enc['attention_mask'][..., 1:].float()
            sample_loss = (token_losses * attn).sum(-1) / attn.sum(-1).clamp(min=1)
            sample_w = attn.sum(-1).long()
        lls.extend(sample_loss.cpu().numpy().tolist())
        ws.extend(sample_w.cpu().numpy().tolist())

    likelihoods, weights = np.array(lls), np.array(ws)
    if aggregate:
        return (likelihoods * weights).sum() / weights.sum()
    return likelihoods, weights


def naturality_score(source_perplexity, target_perplexity):
    """DEPRECATED (superseded by nat_v2 in composite.py). Absolute+relative CE
    naturality score. Retained only for the v1 composite `score` (scoring.py) and
    its golden test; not a generation gate. NOT recalibrated and does not need to be:
    it predates the left-padding CE bug and its thresholds (4 / k_abs 8 / k_rel 20)
    were tuned on the correct bs=1 CE scale, so with calculate_perplexity now fixed
    it operates on the correct scale again (mean corrected CE ~3.76). The args named
    *_perplexity are mean per-token CE, not perplexity. Unlikely to be used going
    forward; kept for backward compatibility. Do not alter the constants here."""
    perpl_scaled_abs = np.maximum(target_perplexity - 4, 0)
    perpl_scaled_rel = np.maximum(
        target_perplexity - np.maximum(source_perplexity, 4), 0
    )
    perplexity_score_abs = 1 / (8 * perpl_scaled_abs + 1)
    perplexity_score_rel = 1 / (20 * perpl_scaled_rel + 1)
    return np.sqrt(perplexity_score_abs * perplexity_score_rel)


