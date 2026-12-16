"""Evaluate base or LoRA fine-tuned models on the 100-string 'r' counting benchmark."""

import argparse
import re
import time
import pandas as pd
import torch
from peft import PeftModel
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from data_gen import build_eval_dataset

WORDS = {
    "zero": 0, "none": 0,
    "once": 1, "twice": 2, "thrice": 3, "one": 1, "two": 2, "three": 3,
    "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12,
}


def extract_number(reply: str, mode: str):
    """Extract predicted integer count from model output according to eval mode."""
    if mode == "lora_spelled":
        m = re.search(r"so the count is\s+(\d+)", reply, re.IGNORECASE)
        if m:
            return int(m.group(1))
        nums = re.findall(r"\d+", reply)
        return int(nums[-1]) if nums else None

    if mode in ("base_direct", "lora_instant"):
        m = re.match(r"\s*(\d+)", reply)
        if m:
            return int(m.group(1))
        reply = "<answer>" + reply

    has_end_think = "</think>" in reply
    final = reply.split("</think>")[-1] if has_end_think else reply

    ans_tag = re.search(r"<answer>\s*(\d+)", final, re.IGNORECASE)
    if ans_tag:
        return int(ans_tag.group(1))

    if not has_end_think and mode == "base_reasoning":
        boxed = re.search(r"\\boxed\{(\d+)\}", final)
        return int(boxed.group(1)) if boxed else None

    said = re.search(r"appears?\s+\**\s*(\d+|[a-z]+)", final, re.IGNORECASE)
    if said:
        word = said.group(1).lower()
        if word.isdigit():
            return int(word)
        if word in WORDS:
            return WORDS[word]

    for pat in [r"\\boxed\{(\d+)\}", r"(\d+)\**\s*(?:times|occurrences|instances)", r"\*\*(\d+)\*\*", r"(\d+)"]:
        m = re.search(pat, final, re.IGNORECASE)
        if m:
            return int(m.group(1))
    return None


def build_prompt(tok, text: str, mode: str) -> str:
    """Build chat-templated prompt for the given evaluation mode."""
    if mode in ("lora_spelled", "lora_instant"):
        user_msg = f"How many times does the letter r appear in : {text}"
        suffix = "</think>\n"
    else:
        user_msg = (
            "Count the exact number of occurrences of the letter 'r' (both lowercase 'r' and uppercase 'R') "
            f"in the following string.\nString: {repr(text)}\n"
            "Respond with your final integer count inside <answer>...</answer> tags, e.g. <answer>3</answer>."
        )
        suffix = "" if mode == "base_reasoning" else "</think>\n<answer>"

    return tok.apply_chat_template([{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True) + suffix


def main():
    parser = argparse.ArgumentParser(description="Run 100-string evaluation benchmark.")
    parser.add_argument("--mode", choices=["base_reasoning", "base_direct", "lora_spelled", "lora_instant"], required=True)
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--output-csv", default=None)
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map="auto")
    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()

    max_tokens = {"base_reasoning": 512, "base_direct": 16, "lora_spelled": 256, "lora_instant": 16}[args.mode]
    dataset = build_eval_dataset()

    t0 = time.time()
    rows = []
    for i in tqdm(range(0, len(dataset), args.batch_size), desc=args.mode):
        batch = dataset[i : i + args.batch_size]
        prompts = [build_prompt(tok, d["text"], args.mode) for d in batch]
        inputs = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        in_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            out_ids = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, pad_token_id=tok.pad_token_id)

        for item, row in zip(batch, out_ids):
            resp = tok.decode(row[in_len:], skip_special_tokens=True)
            pred = extract_number(resp, args.mode)
            parsed = pred is not None
            correct = parsed and (pred == item["true_count"])
            rows.append({
                "text": item["text"],
                "length": item["length"],
                "category": item["category"],
                "true_count": item["true_count"],
                "pred_count": pred,
                "parsed": parsed,
                "correct": correct,
                "abs_error": abs(pred - item["true_count"]) if parsed else None,
                "raw_response": resp,
            })

    elapsed = time.time() - t0
    df = pd.DataFrame(rows)
    if args.output_csv:
        df.to_csv(args.output_csv, index=False)

    print(f"\nMode: {args.mode} | Samples: {len(df)} | Parse: {df['parsed'].mean()*100:.1f}% | "
          f"Exact Match: {df['correct'].mean()*100:.1f}% | MAE: {df.loc[df['parsed'], 'abs_error'].mean():.2f} | Time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
