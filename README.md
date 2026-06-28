# LLM-Surgery 🔬

> **Production-grade LoRA/QLoRA fine-tuning framework for task-specific LLM adaptation — with experiment tracking, evaluation, GGUF export, and a FastAPI inference server.**  
> Fine-tune once. Evaluate rigorously. Ship anywhere.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![HuggingFace](https://img.shields.io/badge/🤗-Transformers-yellow)](https://huggingface.co/)
[![PEFT](https://img.shields.io/badge/PEFT-LoRA%2FQLoRA-blue)](https://github.com/huggingface/peft)

---

## What is LLM-Surgery?

LLM-Surgery is an end-to-end fine-tuning framework that takes a base model from HuggingFace and adapts it for a specific task using LoRA or QLoRA — with production-grade tooling around the entire lifecycle:

| Stage | What LLM-Surgery gives you |
|---|---|
| **Data preparation** | Dataset loader, cleaning, formatting, train/val/test split |
| **Fine-tuning** | LoRA / QLoRA training with configurable rank, alpha, target modules |
| **Evaluation** | ROUGE, BERTScore, task-specific metrics; comparison against base model |
| **Experiment tracking** | MLflow run logging with params, metrics, model artifacts |
| **Inference serving** | FastAPI server with adapter hot-swapping — serve multiple LoRA adapters on one base model |
| **Export** | Merge adapter → base; export to GGUF for llama.cpp / Ollama deployment |
| **Monitoring** | Prometheus metrics: request latency, token throughput, adapter hit rate |

---

## Supported Tasks (out of the box)

| Task | Dataset Format | Metrics |
|---|---|---|
| Instruction following | `{"instruction": ..., "response": ...}` | ROUGE-L, BERTScore |
| Text classification | `{"text": ..., "label": ...}` | Accuracy, F1, Precision, Recall |
| NER | `{"tokens": [...], "labels": [...]}` | Entity-level F1 |
| Summarisation | `{"document": ..., "summary": ...}` | ROUGE-1/2/L, BERTScore |
| Code generation | `{"prompt": ..., "completion": ...}` | pass@k, CodeBLEU |
| Domain Q&A | `{"question": ..., "answer": ...}` | ROUGE-L, Exact Match |

---

## Features

| Feature | Details |
|---|---|
| **QLoRA (4-bit)** | bitsandbytes NF4 quantization — fine-tune 7B on a single 16GB GPU |
| **LoRA (full precision)** | Standard LoRA for smaller models or higher-VRAM setups |
| **Configurable rank** | `r`, `alpha`, `dropout`, `target_modules` — all in YAML |
| **Gradient checkpointing** | Cuts VRAM usage ~40% during backprop |
| **MLflow tracking** | Every run: hyperparams, train/val loss curves, eval metrics, adapter artifact |
| **Adapter hot-swapping** | FastAPI server loads one base model; swaps LoRA adapters per request |
| **GGUF export** | Merge → quantize → export for llama.cpp / Ollama production serving |
| **Base model comparison** | Auto-evaluates fine-tuned vs base on held-out test set |
| **Resumable training** | Checkpoint-based resume — safe against OOM crashes |
| **Dataset validation** | Schema check + data quality report before training starts |

---

## Architecture

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the full training pipeline, serving architecture, and data flow.

---

## Quick Start

```bash
git clone https://github.com/ShreenivasV98/llm-surgery
cd llm-surgery

pip install -e ".[train]"

# Prepare your dataset (example: instruction fine-tuning)
python scripts/prepare_dataset.py \
  --input data/raw/my_dataset.jsonl \
  --task instruction \
  --output data/processed/ \
  --val_split 0.1 \
  --test_split 0.1

# Validate dataset before wasting GPU time
python scripts/validate_dataset.py --path data/processed/

# Launch QLoRA fine-tuning (Mistral-7B on single GPU)
python train.py \
  --config configs/qlora_mistral7b.yaml \
  --experiment_name "domain-qa-v1"

# Evaluate fine-tuned vs base
python evaluate.py \
  --adapter_path outputs/domain-qa-v1/adapter/ \
  --base_model mistralai/Mistral-7B-Instruct-v0.2 \
  --test_data data/processed/test.jsonl \
  --task instruction

# Export to GGUF for Ollama
python scripts/export_gguf.py \
  --adapter_path outputs/domain-qa-v1/adapter/ \
  --base_model mistralai/Mistral-7B-Instruct-v0.2 \
  --output_path exports/domain-qa-v1.gguf \
  --quantization q4_k_m

# Serve with adapter hot-swapping
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

---

## Project Structure

```
llm-surgery/
├── train.py                         # Main training entrypoint
├── evaluate.py                      # Evaluation entrypoint
│
├── configs/
│   ├── qlora_mistral7b.yaml         # QLoRA config for Mistral-7B
│   ├── qlora_llama3_8b.yaml         # QLoRA config for Llama-3-8B
│   ├── lora_phi3_mini.yaml          # LoRA config for Phi-3-mini
│   └── base_config.yaml             # Documented base config with all options
│
├── core/
│   ├── data/
│   │   ├── loader.py                # Dataset loading (HuggingFace Hub + local JSONL)
│   │   ├── formatter.py             # Task-specific prompt formatting
│   │   ├── validator.py             # Schema validation + quality report
│   │   └── splitter.py              # Train/val/test splitting
│   │
│   ├── training/
│   │   ├── trainer.py               # SFTTrainer wrapper with callbacks
│   │   ├── lora_config.py           # LoraConfig / BitsAndBytesConfig builder
│   │   ├── callbacks.py             # MLflow callback, early stopping, checkpoint
│   │   └── utils.py                 # VRAM estimation, dtype selection
│   │
│   ├── evaluation/
│   │   ├── evaluator.py             # Unified evaluator: runs base + fine-tuned
│   │   ├── metrics/
│   │   │   ├── rouge.py
│   │   │   ├── bertscore.py
│   │   │   ├── classification.py    # Accuracy, F1, confusion matrix
│   │   │   └── code.py              # pass@k, CodeBLEU
│   │   └── report.py                # HTML eval report generator
│   │
│   └── export/
│       ├── merger.py                # Merge LoRA adapter into base weights
│       └── gguf_exporter.py         # llama.cpp GGUF conversion wrapper
│
├── api/
│   ├── main.py                      # FastAPI inference server
│   ├── adapter_registry.py          # Hot-swap adapter loader/unloader
│   ├── models.py                    # Request/response Pydantic models
│   └── middleware.py                # Prometheus metrics middleware
│
├── scripts/
│   ├── prepare_dataset.py
│   ├── validate_dataset.py
│   └── export_gguf.py
│
├── data/
│   ├── raw/                         # Drop your raw JSONL here
│   └── processed/                   # Output of prepare_dataset.py
│
├── outputs/                         # Training outputs (gitignored)
├── exports/                         # GGUF exports
├── tests/
│   ├── test_data_pipeline.py
│   ├── test_training.py             # Smoke test on tiny model
│   └── test_api.py
│
├── pyproject.toml
├── Dockerfile.train                 # GPU-enabled training container
├── Dockerfile.serve                 # CPU/GPU inference container
└── docker-compose.yml
```

---

## Configuration Reference

```yaml
# configs/qlora_mistral7b.yaml

model:
  base_model: mistralai/Mistral-7B-Instruct-v0.2
  tokenizer: mistralai/Mistral-7B-Instruct-v0.2
  torch_dtype: bfloat16
  device_map: auto

quantization:
  load_in_4bit: true
  bnb_4bit_quant_type: nf4
  bnb_4bit_compute_dtype: bfloat16
  bnb_4bit_use_double_quant: true    # QLoRA double quantization

lora:
  r: 16                              # LoRA rank
  lora_alpha: 32                     # Scaling factor (alpha/r = 2)
  lora_dropout: 0.05
  bias: none
  task_type: CAUSAL_LM
  target_modules:                    # Mistral-7B attention + MLP layers
    - q_proj
    - k_proj
    - v_proj
    - o_proj
    - gate_proj
    - up_proj
    - down_proj

training:
  output_dir: outputs/
  num_train_epochs: 3
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 4    # Effective batch = 16
  gradient_checkpointing: true
  learning_rate: 2.0e-4
  lr_scheduler_type: cosine
  warmup_ratio: 0.03
  weight_decay: 0.001
  fp16: false
  bf16: true
  max_seq_length: 2048
  packing: false
  logging_steps: 10
  eval_steps: 100
  save_steps: 100
  save_total_limit: 3
  load_best_model_at_end: true

data:
  train_path: data/processed/train.jsonl
  val_path: data/processed/val.jsonl
  task: instruction                  # instruction | classification | ner | summarisation

mlflow:
  experiment_name: llm-surgery
  tracking_uri: http://localhost:5000
```

---

## Inference API

```bash
# Start server (loads base model once; adapters hot-swap per request)
uvicorn api.main:app --host 0.0.0.0 --port 8000

# Generate with fine-tuned adapter
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Explain the cause of the payment timeout error",
    "adapter": "domain-qa-v1",
    "max_new_tokens": 256,
    "temperature": 0.1
  }'

# List loaded adapters
curl http://localhost:8000/adapters

# Load a new adapter at runtime (no server restart)
curl -X POST http://localhost:8000/adapters/load \
  -d '{"name": "domain-qa-v2", "path": "outputs/domain-qa-v2/adapter/"}'
```

---

## Evaluation Output

```
═══════════════════════════════════════════════════════════════
 LLM-Surgery Evaluation Report
 Experiment: domain-qa-v1
 Model: Mistral-7B-Instruct-v0.2 + LoRA adapter
 Test samples: 500
═══════════════════════════════════════════════════════════════

 Metric              Base Model    Fine-tuned    Δ
 ─────────────────────────────────────────────────
 ROUGE-L             0.28          0.61          +117.8%
 BERTScore F1        0.71          0.89          +25.4%
 Exact Match         0.12          0.34          +183.3%

 Latency (p50)       340ms         355ms         +4.4%
 Latency (p95)       890ms         910ms         +2.2%

 VRAM Usage                        8.2 GB (4-bit QLoRA)
 Adapter Size                      42 MB
═══════════════════════════════════════════════════════════════
MLflow run: http://localhost:5000/#/experiments/1/runs/abc123
```

---

## Tech Stack

- **HuggingFace Transformers** — model loading, tokenization, generation
- **PEFT** — LoRA / QLoRA adapter management
- **TRL (SFTTrainer)** — supervised fine-tuning training loop
- **bitsandbytes** — 4-bit NF4 quantization (QLoRA)
- **MLflow** — experiment tracking, metric logging, adapter artifact storage
- **FastAPI** — inference API with adapter registry
- **llama.cpp** — GGUF export + quantization (via subprocess)
- **ROUGE / BERTScore** — evaluation metrics
- **Prometheus** — inference metrics (latency, throughput, adapter hits)

---

## Roadmap

- [ ] DPO (Direct Preference Optimization) training support
- [ ] Multi-GPU training via DeepSpeed ZeRO-3
- [ ] Automatic hyperparameter search (Optuna)
- [ ] vLLM serving backend option
- [ ] LangSmith prompt trace integration for eval

---

## License

MIT © [Shreenivas V](https://github.com/ShreenivasV98)
