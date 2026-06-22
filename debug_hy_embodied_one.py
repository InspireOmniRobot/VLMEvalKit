#!/usr/bin/env python3
"""Debug HY-Embodied-0.5-X on one RealWorldQA sample."""

from __future__ import annotations

import argparse
import os
import time

import torch

from vlmeval.config import supported_VLM
from vlmeval.dataset import build_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="RealWorldQA")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--answer-prefix", action="store_true")
    args = parser.parse_args()

    os.environ["HY_MAX_NEW_TOKENS"] = str(args.max_new_tokens)
    os.environ["HY_TEMPERATURE"] = str(args.temperature)

    dataset = build_dataset(args.dataset)
    if dataset is None:
        raise RuntimeError(f"failed to build dataset: {args.dataset}")

    model = supported_VLM["HY-Embodied-0.5-X"]()
    model.set_dump_image(dataset.dump_image)

    line = dataset.data.iloc[args.index]
    message = dataset.build_prompt(line)
    content = model._to_content(model.preproc_content(message))
    messages = [{"role": "user", "content": content}]

    rendered = model.processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=model.enable_thinking,
    )
    if args.answer_prefix and not model.enable_thinking:
        rendered += "<answer>\n"
        images = [item["image"] for item in content if "image" in item]
        videos = [item["video"] for item in content if "video" in item]
        inputs = model.processor(
            text=[rendered],
            images=images or None,
            videos=videos or None,
            return_tensors="pt",
        ).to(model.model.device)
    else:
        inputs = model.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=model.enable_thinking,
        ).to(model.model.device)

    tokenizer = model.processor.tokenizer
    print(f"dataset={args.dataset} index={line['index']}")
    print(f"max_new_tokens={model.max_new_tokens} temperature={model.temperature}")
    print(f"eos_token={tokenizer.eos_token!r} eos_token_id={tokenizer.eos_token_id}")
    print(f"pad_token={tokenizer.pad_token!r} pad_token_id={tokenizer.pad_token_id}")
    print(f"input_ids_shape={tuple(inputs.input_ids.shape)}")
    print("rendered_prompt_head:")
    print(rendered[:1200])
    print("rendered_prompt_tail:")
    print(rendered[-500:])

    generation_kwargs = dict(
        max_new_tokens=model.max_new_tokens,
        use_cache=True,
        do_sample=model.temperature > 0,
        temperature=model.temperature if model.temperature > 0 else None,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    generation_kwargs = {key: value for key, value in generation_kwargs.items() if value is not None}

    torch.cuda.synchronize() if torch.cuda.is_available() else None
    start = time.time()
    with torch.no_grad():
        generated_ids = model.model.generate(**inputs, **generation_kwargs)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    elapsed = time.time() - start

    output_ids = generated_ids[:, inputs.input_ids.shape[1]:]
    output = tokenizer.batch_decode(
        output_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )[0]
    clean_output = tokenizer.batch_decode(
        output_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    print(f"elapsed={elapsed:.2f}s output_tokens={output_ids.shape[1]}")
    print("raw_output:")
    print(output)
    print("clean_output:")
    print(clean_output)


if __name__ == "__main__":
    main()
