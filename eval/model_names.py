RU_EN_MODEL_NAME = 'Helsinki-NLP/opus-mt-ru-en'
EN_RU_DOSTOEVSKY_MODEL_NAME = "abragin/opus-mt-en-ru-ft-dostoevsky"
EN_RU_TOLSTOY_MODEL_NAME = "abragin/opus-mt-en-ru-ft-tolstoy"
GPT_SMALL_TST_MODEL_NAME = "abragin/rugpt3small_tst"
LABSE_MODEL_NAME = "cointegrated/LaBSE-en-ru"
PERPL_MODEL_NAME = 'ai-forever/rugpt3small_based_on_gpt2'

# The scorer snapshot registry (task 2026-12-13-hub-free-scorer-loads, S2;
# decisions 2-5). One entry per scorer model: the Hub id, the pinned 40-char
# commit sha, and the required files of that commit. `files` is the Hub file
# list at the pin (`HfApi().list_repo_tree(repo, revision=sha, recursive=True)`,
# files only, fetched 2026-12-15) minus these root-level files:
# `pytorch_model.bin`, `*.msgpack`, `*.h5`, `README.md`, `.gitattributes`
# (the denies are anchored at the root, so LaBSE keeps `2_Dense/*`). The
# lists are written literally here so that importing this module makes no Hub
# call; `tst_utils/eval/check_snapshot_registry.py` re-checks them against
# the Hub. `tst_utils/eval/local_snapshots.py` is the only reader. One
# per-entry exclusion (S2 finding, 2026-12-15): the rubert-tiny2 entry drops
# `.gitignore`, `1_Pooling/config.json`, `modules.json`,
# `sentence_bert_config.json` and `tinybert-ru-labse-adapter-v2.pt` --
# sentence-transformers files and a git file that no in-scope load reads
# (every in-scope tiny2 load is a SentenceAligner, which reads none of
# them), so without the exclusion strict mode would raise for tiny2 in
# every container.
SCORER_SNAPSHOTS = {
    "ai-forever/ruRoberta-large": {
        "revision": "cc30a74bcda300cab3dacede42fd995094203403",
        "files": [
            "config.json",
            "merges.txt",
            "model.safetensors",
            "vocab.json",
        ],
    },
    "ai-forever/rugpt3small_based_on_gpt2": {
        "revision": "0dc3542988c6f6475797ce6d019dce7cb0081e86",
        "files": [
            "config.json",
            "merges.txt",
            "model.safetensors",
            "special_tokens_map.json",
            "tokenizer_config.json",
            "vocab.json",
        ],
    },
    # S2 finding, 2026-12-15: the 5 excluded files are sentence-transformers
    # files and a git file, and no in-scope load reads them.
    "cointegrated/rubert-tiny2": {
        "revision": "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae",
        "files": [
            "config.json",
            "model.safetensors",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.txt",
        ],
    },
    "bert-base-multilingual-cased": {
        "revision": "3f076fdb1ab68d5b2880cb87a0886f315b8146f8",
        "files": [
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.txt",
        ],
    },
    "Gherman/bert-base-NER-Russian": {
        "revision": "fc6b2c5a2c5d7c82da7416f7fd9c055159bbb984",
        "files": [
            "config.json",
            "model.safetensors",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.txt",
        ],
    },
    "cointegrated/LaBSE-en-ru": {
        "revision": "cf0714e606d4af551e14ad69a7929cd6b0da7f7e",
        "files": [
            "1_Pooling/config.json",
            "2_Dense/config.json",
            "2_Dense/pytorch_model.bin",
            "config.json",
            "model.safetensors",
            "modules.json",
            "sentence_bert_config.json",
            "special_tokens_map.json",
            "tokenizer_config.json",
            "vocab.txt",
        ],
    },
}

# The Hub commit the LaBSE loads pin, derived from the registry entry above
# so the two can never drift (task 2026-12-13-hub-free-scorer-loads, S3): the
# registry is the one pin source. (Measured on tallin on 2026-10-06: the only
# snapshot in the cache, and the value the unpinned load already resolved.)
LABSE_REVISION = SCORER_SNAPSHOTS["cointegrated/LaBSE-en-ru"]["revision"]

STYLE_MODEL = "abragin/ruBert-style-v2"
# The entry of style_encoders.json that STYLE_MODEL names.
STYLE_ENCODER_KEY = "base_v2"


def style_encoder_key():
    """The pinned style encoder key, read at call time (task 5.2).

    This is the one pin source. Readers call it whenever they need the
    default encoder instead of copying `STYLE_ENCODER_KEY` at import or
    definition time, so a patch of `model_names.STYLE_ENCODER_KEY` (a test,
    or the pin commit) reaches every reader.
    """
    return STYLE_ENCODER_KEY
