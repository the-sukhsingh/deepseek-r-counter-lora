# Character-Level Counting in LLMs via Spelled-Out LoRA Fine-Tuning

Fine-tuning **`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`** with LoRA (`r=16`, `alpha=32`) and on-the-fly synthetic data generation to count `'r'`/`'R'` occurrences in strings of length 3–50.

## Key Results (100-String Held-Out Benchmark, Case-Insensitive)

| Model / Mode | Parse Rate | Exact Match | MAE | Time | Len 3–15 | Len 16–30 | Len 31–50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (Without Reasoning) | 100.0% | 20.0% | 2.23 | 4.2s | 43.2% | 10.3% | 2.9% |
| Base (With Reasoning) | 51.0% | 37.0% | 0.61 | 96.1s | 73.0% | 31.0% | 2.9% |
| **Instant LoRA (2.7 min, 3,040 examples)** | **100.0%** | **49.0%** | **0.74** | **1.8s** | **78.4%** | **41.4%** | **23.5%** |
| **Spelled LoRA (30 min, 12,960 examples)** | **100.0%** | **97.0%** | **0.03** | 29.7s | **94.6%** | **96.6%** | **100.0%** |

## Repository Structure

- `data_gen.py`: Held-out 100-string benchmark builder, `spell()` target formatter (`r(1) f o s t r(2)\nso the count is 2`), and infinite non-leaking training string sampler.
- `train.py`: Time-limited LoRA training loop (`--mode spelled|instant`) with `-100` prompt label masking and periodic checkpointing.
- `evaluate.py`: 100-string evaluation harness for base and fine-tuned models.
- `01_baseline_eval_deepseek.ipynb`: Initial Colab baseline evaluation notebook.
- `paper/main.tex` & `paper/main.pdf`: LaTeX research paper documenting the methodology, experiments, and findings.

## Quickstart

```bash
pip install -r requirements.txt

# Train Spelled LoRA (With Reasoning) for 30 minutes
python train.py --mode spelled --train-minutes 30

# Train Instant LoRA (Without Reasoning) for 3 minutes
python train.py --mode instant --train-minutes 3

# Evaluate
python evaluate.py --mode lora_spelled --adapter-path r-counter-lora
python evaluate.py --mode lora_instant --adapter-path r-counter-instant-lora
```
