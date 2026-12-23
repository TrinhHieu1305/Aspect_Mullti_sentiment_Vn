"""PhoBERT text preparation and checkpoint identity for the ResNet baseline."""

import json
import os
from pathlib import Path
from phobert_common.config import digest


def encode_aspect(tokenizer, text, aspect, auxiliary, text_encoder="xlm-roberta"):
    prefix = aspect.lower().replace("_", " ")
    if text_encoder == "phobert":
        context = f"{prefix} </s></s> {text}"
    else:
        context = f"{aspect} </s></s> {text}".lower().replace("_", " ")
    if auxiliary is None:
        tokens = tokenizer(
            context,
            max_length=170,
            truncation=True,
            padding="max_length",
            return_token_type_ids=True,
        )
    else:
        tokens = tokenizer(
            context,
            auxiliary,
            max_length=170,
            truncation="only_first",
            padding="max_length",
            return_token_type_ids=True,
        )
    if text_encoder == "phobert":
        tokens["token_type_ids"] = [0] * len(tokens["input_ids"])
    return tokens


def build_phobert_text(
    model_path,
    vncorenlp_dir,
    cache_dir,
    tokenizer_path=None,
    noise_normalization="off",
    protect_unicode=None,
    normalization_profile="full",
):
    from phobert_common.preprocessing.normalization_v3 import validate_mode

    validate_mode(noise_normalization)
    from transformers import PhobertTokenizer, AutoConfig
    from phobert_common.local_assets import validate_model_folder
    from phobert_common.preprocessing.vietnamese import VietnamesePreprocessor

    validate_model_folder(model_path, "text")
    validate_model_folder(vncorenlp_dir, "vncorenlp")
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if config.hidden_size != 768:
        raise ValueError("FCMF requires PhoBERT hidden_size=768")
    tokenizer = PhobertTokenizer.from_pretrained(
        tokenizer_path or model_path, local_files_only=True
    )
    if len(tokenizer) != config.vocab_size:
        raise ValueError("PhoBERT tokenizer/model vocabulary size mismatch")
    # Some py_vncorenlp versions change cwd during JVM setup.
    original_cwd = Path.cwd()
    try:
        segmenter = VietnamesePreprocessor(
            Path(vncorenlp_dir).resolve(),
            Path(cache_dir).resolve(),
            noise_normalization=noise_normalization,
            protect_unicode=protect_unicode,
            normalization_profile=normalization_profile,
        )
    finally:
        os.chdir(original_cwd)
    metadata = {
        "text_encoder": "phobert",
        "format": "fcmf-phobert-resnet-v1",
        "max_length": 170,
        "config": config.to_dict(),
        "vocab": digest(tokenizer.get_vocab()),
        "merges": digest(sorted((list(k), v) for k, v in tokenizer.bpe_ranks.items())),
        "preprocessing": segmenter.metadata,
    }
    # A relocated copy of the same local model must retain its identity.
    metadata["config"].pop("_name_or_path", None)
    metadata["config"].pop("transformers_version", None)
    return tokenizer, segmenter, metadata


def validate_checkpoint(checkpoint, expected):
    actual = checkpoint.get("text_metadata")
    if isinstance(actual, dict):
        from phobert_common.preprocessing.normalization_v3 import validate_mode

        preprocessing = actual.get("preprocessing")
        if isinstance(preprocessing, dict):
            normalization = preprocessing.get("noise_normalization")
            if isinstance(normalization, dict):
                validate_mode(normalization.get("mode", "off"))
    if actual != expected:
        raise ValueError("Checkpoint text encoder/tokenizer/preprocessing identity mismatch")


def save_text_bundle(output_dir, tokenizer, metadata, args):
    root = Path(output_dir)
    tokenizer.save_pretrained(root / "tokenizer")
    (root / "text_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (root / "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
