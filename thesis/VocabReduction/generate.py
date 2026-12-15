"""Beam search used for every translation measurement."""

from VocabReduction.config import EARLY_STOPPING, NUM_BEAMS


def generation_kwargs(max_length):
    return {
        "num_beams": NUM_BEAMS,
        "early_stopping": EARLY_STOPPING,
        "max_length": max_length,
    }


def note_generation_config(model):
    config = model.generation_config
    print(
        "generation_config "
        f"num_beams={config.num_beams} "
        f"max_length={config.max_length} "
        f"early_stopping={config.early_stopping} "
        f"length_penalty={config.length_penalty}"
    )


def translate_batch(model, source_tokenizer, target_tokenizer, texts, source_lang, target_lang, max_length):
    source_tokenizer.src_lang = source_lang
    inputs = source_tokenizer(
        list(texts),
        return_tensors="pt",
        padding=True,
        truncation=True,
    ).to(model.device)
    forced_bos_token_id = target_tokenizer.encode(target_lang, add_special_tokens=False)[0]
    translated = model.generate(
        **inputs,
        forced_bos_token_id=forced_bos_token_id,
        **generation_kwargs(max_length),
    )
    return target_tokenizer.batch_decode(translated, skip_special_tokens=True)
