"""Load a tied mBART checkpoint or rebuild an untied encoder and decoder."""

from pathlib import Path

from VocabReduction.config import HUB_MODEL
from VocabReduction.generate import note_generation_config


def load_model(model_dir, model_type="standard", device="cuda", dtype="fp32"):
    if model_type in {"sym", "standard", "hub"}:
        return load_standard(model_dir, device=device, dtype=dtype)
    if model_type == "asym":
        return load_asymmetric(model_dir, device=device, dtype=dtype)
    raise ValueError(f"Unknown model type {model_type}")


def load_standard(model_dir, device="cuda", dtype="fp32"):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    print(f"Loading model from {model_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir)
    model = move_model(model, device, dtype)
    print(f"Model loaded on {device} ({dtype})")
    note_generation_config(model)
    return model, tokenizer, tokenizer


def load_asymmetric(model_dir, device="cuda", dtype="fp32"):
    import torch
    import torch.nn as nn
    import numpy as np
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    model_dir = Path(model_dir)
    source_dir = model_dir / "source_tokenizer"
    target_dir = model_dir / "target_tokenizer"
    weights = model_dir / "asym_mbart_ft.pt"
    source_keep = source_dir / "source_embedding_keep.npy"
    target_keep = target_dir / "target_embedding_keep.npy"

    print(f"Loading base model from {HUB_MODEL}...")
    source_tokenizer = AutoTokenizer.from_pretrained(source_dir)
    target_tokenizer = AutoTokenizer.from_pretrained(target_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(HUB_MODEL)
    fine_tuned = torch.load(weights, map_location="cpu")
    keep_target = np.load(target_keep)

    new_output = model.get_output_embeddings().weight.data[keep_target, :]
    target_size = target_tokenizer.vocab_size
    width = model.config.d_model
    decoder = nn.Embedding(target_size, width)
    lm_head = nn.Linear(width, target_size, bias=False)
    decoder.weight.data = new_output.clone()
    lm_head.weight.data = new_output.clone()

    if source_keep.is_file():
        keep_source = np.load(source_keep)
        source_size = source_tokenizer.vocab_size
        encoder = nn.Embedding(source_size, width)
        encoder.weight.data = model.get_input_embeddings().weight.data[keep_source, :]
        model.model.encoder.embed_tokens = encoder
    else:
        print("No source keep file; encoder vocabulary stays at the base size.")

    model.model.decoder.embed_tokens = decoder
    model.lm_head = lm_head
    model.model.shared = None
    model.config.tie_word_embeddings = False
    model.config.vocab_size = target_size
    model.final_logits_bias = torch.zeros((1, target_size), dtype=model.final_logits_bias.dtype)
    print("Asymmetric layout reconstructed.")
    model.load_state_dict(fine_tuned)
    model = move_model(model, device, dtype)
    print(f"Model loaded on {device} ({dtype})")
    note_generation_config(model)
    return model, source_tokenizer, target_tokenizer


def move_model(model, device, dtype):
    import torch

    if device == "cpu" and dtype != "fp32":
        print("CPU evaluation stays in FP32.")
        dtype = "fp32"
    torch_dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype]
    return model.to(device=device, dtype=torch_dtype)
