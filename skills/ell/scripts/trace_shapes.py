"""Print a model's key config values and the real tensor shapes through one forward pass.

Usage:
    python trace_shapes.py HuggingFaceTB/SmolLM2-135M "Hello world !"
    python trace_shapes.py HuggingFaceTB/SmolLM2-135M "Hello world !" --layers 2 --depth 4
    python trace_shapes.py HuggingFaceTB/SmolVLM-256M-Instruct "What is in this image?" --image cat.jpg

Vision-language models (configs with a vision_config) go through their processor with an
image; without --image a blank 512x512 image is used. Needs torch and transformers
(and pillow for VLMs). Downloads the model weights on first run.
"""

import argparse

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
)

CONFIG_KEYS = [
    "model_type",
    "hidden_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "intermediate_size",
    "num_hidden_layers",
    "vocab_size",
    "hidden_act",
    "tie_word_embeddings",
    "rope_theta",
    "max_position_embeddings",
]

VISION_KEYS = ["model_type", "hidden_size", "num_attention_heads", "intermediate_size",
               "num_hidden_layers", "image_size", "patch_size", "num_channels"]


def shape_of(x):
    if hasattr(x, "to_tuple"):  # transformers ModelOutput
        return shape_of(x[0])
    if isinstance(x, torch.Tensor):
        return list(x.shape)
    if isinstance(x, (tuple, list)):
        shapes = [shape_of(i) for i in x if shape_of(i) is not None]
        return shapes[0] if len(shapes) == 1 else (shapes or None)
    return None


def print_section(title, cfg, keys):
    print(f"== {title} ==")
    for key in keys:
        if getattr(cfg, key, None) is not None:
            print(f"{key:>24}: {getattr(cfg, key)}")
    heads = getattr(cfg, "num_attention_heads", None)
    hidden = getattr(cfg, "hidden_size", None)
    if heads and hidden and not getattr(cfg, "head_dim", None):
        print(f"{'head_dim (derived)':>24}: {hidden // heads}")


def print_config(config):
    text_config = getattr(config, "text_config", None) or config
    print_section("config" if text_config is config else "text config", text_config, CONFIG_KEYS)
    vision_config = getattr(config, "vision_config", None)
    if vision_config is not None:
        print()
        print_section("vision config", vision_config, VISION_KEYS)
        for key in ("scale_factor", "image_token_id"):
            if getattr(config, key, None) is not None:
                print(f"{key:>24}: {getattr(config, key)}")


def load_inputs(args, config):
    """Return (model, inputs, tokenizer) for a text-only LM or a VLM."""
    if getattr(config, "vision_config", None) is None:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        inputs = tokenizer(args.text, return_tensors="pt")
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, attn_implementation="eager")
        return model, inputs, tokenizer

    from PIL import Image

    image = Image.open(args.image).convert("RGB") if args.image else Image.new("RGB", (512, 512), "white")
    processor = AutoProcessor.from_pretrained(args.model)
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": args.text}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=[image], return_tensors="pt")
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.float32, attn_implementation="eager")
    print(f"\n== image ==\nsize: {image.size}  pixel_values: {list(inputs['pixel_values'].shape)}")
    return model, inputs, processor.tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("text", nargs="?", default="Hello world !")
    parser.add_argument("--layers", type=int, default=1, help="how many decoder layers to trace")
    parser.add_argument("--image", help="image path for vision-language models")
    parser.add_argument("--depth", type=int, default=5, help="max module nesting depth to print")
    args = parser.parse_args()

    config = AutoConfig.from_pretrained(args.model)
    print_config(config)

    model, inputs, tokenizer = load_inputs(args, config)
    model.eval()
    ids = inputs["input_ids"]
    tokens = tokenizer.convert_ids_to_tokens(ids[0])
    print("\n== tokens ==")
    if len(tokens) > 40:
        image_token = getattr(tokenizer, "image_token", None) or "<image>"
        print(f"tokens: {len(tokens)} total, {tokens.count(image_token)} of them {image_token!r}")
        print(f"first:  {tokens[:12]}")
    else:
        print(f"tokens: {tokens}")
        print(f"ids:    {ids[0].tolist()}")
    print(f"input_ids shape: {list(ids.shape)}")

    def keep(name):
        parts = name.split(".")
        if len(parts) > args.depth:
            return False
        for i, part in enumerate(parts):
            if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                if int(parts[i + 1]) >= args.layers:
                    return False
        return True

    print("\n== forward pass (module: input -> output) ==")
    hooks = []
    for name, module in model.named_modules():
        if not name or not keep(name):
            continue

        def hook(mod, inp, kwargs, out, name=name):
            first = inp if inp else kwargs.get("hidden_states", kwargs.get("input_ids"))
            print(f"{name:<45} {str(shape_of(first)):<22} -> {shape_of(out)}  ({type(mod).__name__})")

        hooks.append(module.register_forward_hook(hook, with_kwargs=True))

    with torch.no_grad():
        out = model(**inputs, use_cache=True, output_attentions=True)
    for h in hooks:
        h.remove()

    print("\n== outputs ==")
    print(f"logits: {list(out.logits.shape)}")
    if out.attentions:
        print(f"attention weights (softmax(QK^T), layer 0): {list(out.attentions[0].shape)}")
    cache = out.past_key_values
    if cache is not None:
        layer0 = cache.layers[0] if hasattr(cache, "layers") else cache[0]
        k = layer0.keys if hasattr(layer0, "keys") and isinstance(layer0.keys, torch.Tensor) else layer0[0]
        v = layer0.values if hasattr(layer0, "values") and isinstance(layer0.values, torch.Tensor) else layer0[1]
        print(f"kv cache: {len(cache)} layers, layer 0 keys {list(k.shape)}, values {list(v.shape)}")


if __name__ == "__main__":
    main()
