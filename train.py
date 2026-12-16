"""On-the-fly LoRA fine-tuning script for character-level 'r' counting."""

import argparse
import os
import random
import time
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from data_gen import build_eval_dataset, sample_training_string, spell


def parse_args():
    parser = argparse.ArgumentParser(description="Train a LoRA adapter to count 'r' in strings.")
    parser.add_argument("--mode", choices=["spelled", "instant"], default="spelled")
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    parser.add_argument("--train-minutes", type=float, default=30.0)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out", default=None)
    parser.add_argument("--resume", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    batch_size = args.batch_size or (32 if args.mode == "instant" else 16)
    out_dir = args.out or (f"r-counter-{args.mode}-lora" if args.mode == "instant" else "r-counter-lora")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map="auto")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False

    if args.resume and os.path.exists(args.resume):
        lora_model = PeftModel.from_pretrained(model, args.resume, is_trainable=True)
    else:
        lora_model = get_peft_model(
            model,
            LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.0,
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ),
        )

    lora_model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in lora_model.parameters() if p.requires_grad], lr=args.lr)

    held_out = {d["text"] for d in build_eval_dataset()}
    rng = random.Random(int(time.time()))

    def make_example():
        s = sample_training_string(rng, held_out)
        user_msg = f"How many times does the letter r appear in : {s}"
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        ) + "</think>\n"
        spelled_ans, count = spell(s, case_sensitive=False)
        answer = str(count) if args.mode == "instant" else spelled_ans
        return prompt, answer

    def make_batch():
        ids, labels = [], []
        for _ in range(batch_size):
            prompt, answer = make_example()
            p = tok(prompt, add_special_tokens=False).input_ids
            a = tok(answer + tok.eos_token, add_special_tokens=False).input_ids
            ids.append(p + a)
            labels.append([-100] * len(p) + a)

        max_len = max(map(len, ids))
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        x = torch.tensor([i + [pad] * (max_len - len(i)) for i in ids], device=lora_model.device)
        y = torch.tensor([l + [-100] * (max_len - len(l)) for l in labels], device=lora_model.device)
        mask = torch.tensor([[1] * len(i) + [0] * (max_len - len(i)) for i in ids], device=lora_model.device)
        return x, y, mask

    lora_model.train()
    start = time.time()
    last_save = start
    step = 0
    seen = 0

    while time.time() - start < args.train_minutes * 60:
        if time.time() - last_save > 10 * 60:
            lora_model.save_pretrained(out_dir)
            last_save = time.time()
            print(f"Checkpoint saved at {(time.time() - start) / 60:.1f} min -> {out_dir}", flush=True)

        x, y, mask = make_batch()
        loss = lora_model(input_ids=x, attention_mask=mask, labels=y).loss
        loss.backward()
        opt.step()
        opt.zero_grad()

        step += 1
        seen += batch_size
        if step % 25 == 0:
            print(
                f"step {step:4d} | examples {seen:6d} | loss {loss.item():.4f} | {(time.time() - start) / 60:.1f} min",
                flush=True,
            )

    lora_model.save_pretrained(out_dir)
    print(f"DONE ({args.train_minutes} min): {step} steps, {seen} examples -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
