"""Optional single parse of a local and explicitly supported Gemma tokenizer."""

import hashlib
import json
from pathlib import Path

from halo.env import env_flag

# Only the tokenizer assets are pinned. No sample or output hashes are used.
_ASSETS = {
    "chat_template.jinja": "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4",
    "config.json": "ed0c1eb3633de771906e9ba004a44cc5635bcc06ee2062077c3d2e88a50707d3",
    "generation_config.json": "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de",
    "processor_config.json": "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c",
    "tokenizer.json": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
    "tokenizer_config.json": "9f4fec4b1dc6ecddf8f4a92e9caea5971c0e67d81309f3f9066a2bee8c362633",
}


def try_local_gemma(config):
    if not env_flag("HALO_LOCAL_GEMMA") or config.mode != "text" or config.trust_remote_code:
        return None
    try:
        import tokenizers  # noqa: PLC0415
        import transformers  # noqa: PLC0415

        if transformers.__version__ != "5.24.1" or tokenizers.__version__ != "0.23.1":
            return None
        path = Path(config.model_name_or_path)
        if not path.is_dir() or not (path / "tokenizer.json").is_file():
            return None
        extra = {p.name for p in path.iterdir()} - _ASSETS.keys()
        if extra - {".cache", ".gitattributes", "model.safetensors.index.json", "README.md"}:
            return None
        for name, digest in _ASSETS.items():
            if hashlib.sha256((path / name).read_bytes()).hexdigest() != digest:
                return None
        return load_direct(path)
    except (OSError, AttributeError, ValueError, TypeError, RuntimeError, ImportError, KeyError, OverflowError):
        return None


def load_direct(path):
    """Construct GemmaTokenizer without _from_pretrained's two extra full
    parses of tokenizer.json, applying the same normalisation in Python."""
    from transformers.models.gemma.tokenization_gemma import GemmaTokenizer  # noqa: PLC0415
    from transformers.tokenization_utils_base import AddedToken  # noqa: PLC0415

    cfg_path = path / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg.pop("tokenizer_class", None)

    default_attrs = set(GemmaTokenizer.SPECIAL_TOKENS_ATTRIBUTES)
    model_specific = {}
    for key in list(cfg):
        if key not in default_attrs and key.endswith("_token") and isinstance(cfg[key], (str, AddedToken)):
            model_specific[key] = cfg.pop(key)
    if model_specific:
        cfg["model_specific_special_tokens"] = model_specific

    for key in ("bos_token", "eos_token", "pad_token", "mask_token", "unk_token"):
        if isinstance(cfg.get(key), str):
            cfg[key] = AddedToken(cfg[key], normalized=False, special=True)

    chat = path / "chat_template.jinja"
    if chat.is_file():
        cfg["chat_template"] = chat.read_text(encoding="utf-8")

    cfg["name_or_path"] = str(path)
    cfg["is_local"] = True
    cfg["local_files_only"] = True
    tok = GemmaTokenizer(tokenizer_file=str(path / "tokenizer.json"), **cfg)
    # _from_pretrained records this bookkeeping key from tokenizer.json; the
    # backend already carries the same 24 added tokens, so restore it here so
    # init_kwargs also match exactly. It has no effect on encoding.
    tok.init_kwargs["added_tokens_decoder"] = dict(tok.added_tokens_decoder)
    return tok
