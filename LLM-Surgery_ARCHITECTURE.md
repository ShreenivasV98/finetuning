# LLM-Surgery — Architecture

## System Overview

LLM-Surgery has four independent pipeline stages that can be run end-to-end or individually:

```
[1] Data Pipeline → [2] Training Pipeline → [3] Evaluation Pipeline → [4] Serving Layer
```

Each stage is configurable via YAML and tracked in MLflow. No stage hardcodes a model name, task, or metric.

---

## End-to-End Flow

```
Raw Dataset (JSONL/CSV/HF Hub)
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│                    DATA PIPELINE                              │
│                                                               │
│  Loader → Formatter → Validator → Splitter                   │
│                                                               │
│  Output: train.jsonl / val.jsonl / test.jsonl                │
│          + data_quality_report.json                           │
└───────────────────────────────────────┬───────────────────────┘
                                        │
                                        ▼
┌───────────────────────────────────────────────────────────────┐
│                   TRAINING PIPELINE                           │
│                                                               │
│  Base Model (HuggingFace)                                     │
│       │                                                       │
│       ├─ BitsAndBytesConfig (4-bit NF4) ─► Quantized Model   │
│       │                                                       │
│       └─ LoraConfig (r, alpha, target_modules)               │
│               │                                               │
│               ▼                                               │
│          PeftModel (base + LoRA adapter)                      │
│               │                                               │
│               ▼                                               │
│          SFTTrainer                                           │
│          ├─ Dataset: train / val                              │
│          ├─ MLflow callback → logs loss curves, LR, VRAM     │
│          ├─ Checkpoint callback → saves every N steps        │
│          └─ Early stopping callback                           │
│               │                                               │
│               ▼                                               │
│          outputs/{experiment}/                                │
│          ├─ adapter_config.json                               │
│          ├─ adapter_model.safetensors                         │
│          └─ training_args.json                                │
└───────────────────────────────────────┬───────────────────────┘
                                        │
                                        ▼
┌───────────────────────────────────────────────────────────────┐
│                  EVALUATION PIPELINE                          │
│                                                               │
│  Load base model → generate on test set → compute metrics    │
│  Load fine-tuned → generate on test set → compute metrics    │
│  Compare → produce diff report                               │
│                                                               │
│  Metrics per task:                                            │
│  ├─ instruction:     ROUGE-L, BERTScore F1                   │
│  ├─ classification:  Accuracy, Macro-F1, Confusion Matrix    │
│  ├─ ner:             Entity-level Precision/Recall/F1        │
│  ├─ summarisation:   ROUGE-1/2/L, BERTScore                  │
│  └─ code:            pass@k, CodeBLEU                        │
│                                                               │
│  MLflow: log all metrics + eval_results.json artifact        │
└───────────────────────────────────────┬───────────────────────┘
                                        │
                              ┌─────────▼────────────┐
                              │   EXPORT (optional)  │
                              │                      │
                              │ Merge adapter → base │
                              │ Convert → GGUF       │
                              │ (q4_k_m / q8_0)      │
                              │ Deploy via Ollama    │
                              └─────────┬────────────┘
                                        │
                                        ▼
┌───────────────────────────────────────────────────────────────┐
│                     SERVING LAYER                             │
│                                                               │
│  One base model loaded in GPU memory                          │
│  Multiple LoRA adapters registered in AdapterRegistry        │
│                                                               │
│  POST /generate?adapter=domain-qa-v1                         │
│       │                                                       │
│       ├─ AdapterRegistry.get("domain-qa-v1")                 │
│       │   → peft_model.set_adapter("domain-qa-v1")           │
│       │                                                       │
│       └─ model.generate(prompt, **generation_config)         │
│              → response                                       │
│                                                               │
│  Prometheus metrics:                                          │
│  ├─ inference_latency_seconds{adapter}                       │
│  ├─ tokens_generated_total{adapter}                          │
│  └─ adapter_load_count{adapter}                              │
└───────────────────────────────────────────────────────────────┘
```

---

## Training Pipeline — Detailed

### QLoRA Memory Layout

```
GPU Memory during QLoRA training (Mistral-7B, 16GB GPU):

Base model weights (quantized to 4-bit NF4):     ~3.5 GB
LoRA adapter weights (full bf16):                ~0.08 GB
Gradients (only adapter weights):                ~0.08 GB
Optimizer states (AdamW, adapter only):          ~0.16 GB
Activation memory (with gradient checkpointing): ~2.5 GB
Input batch + KV cache:                          ~1.5 GB
                                               ─────────
Total:                                           ~7.8 GB  ✓ fits on 16GB
```

### LoRA Target Module Selection

```
Mistral-7B / Llama-3 architecture:

  Attention:    q_proj, k_proj, v_proj, o_proj      ← always include
  MLP:          gate_proj, up_proj, down_proj        ← include for instruction tasks
  Embeddings:   embed_tokens, lm_head                ← only for token-level tasks (NER)

  Rule of thumb:
    Classification tasks  → attention only (q, k, v, o)
    Instruction/QA tasks  → attention + MLP
    Embedding adaptation  → all + embeddings
```

### Training Loop

```python
# Simplified training loop structure

model = AutoModelForCausalLM.from_pretrained(
    base_model,
    quantization_config=BitsAndBytesConfig(**bnb_config),
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

model = prepare_model_for_kbit_training(model)           # Freeze base weights
model = get_peft_model(model, LoraConfig(**lora_config)) # Attach LoRA adapters

trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
    args=TrainingArguments(**training_args),
    formatting_func=format_prompt,                       # Task-specific formatter
    callbacks=[
        MLflowCallback(experiment_name),                 # Custom: logs to MLflow
        EarlyStoppingCallback(patience=3),
        CheckpointCallback(save_steps=100)
    ]
)

trainer.train()
trainer.save_model(output_dir)                           # Saves adapter only (~40MB)
```

---

## Data Pipeline — Detailed

### Prompt Formatting per Task

```python
# Instruction task
def format_instruction(sample):
    return f"""### Instruction:
{sample['instruction']}

### Response:
{sample['response']}"""

# Classification task  
def format_classification(sample):
    return f"""### Text:
{sample['text']}

### Label:
{sample['label']}"""

# Summarisation task
def format_summarisation(sample):
    return f"""### Document:
{sample['document']}

### Summary:
{sample['summary']}"""
```

### Dataset Validation Report

```
data_quality_report.json:
{
  "total_samples": 10000,
  "train": 8000, "val": 1000, "test": 1000,
  "avg_input_tokens": 312,
  "avg_output_tokens": 87,
  "max_input_tokens": 1847,
  "samples_exceeding_max_seq_length": 23,      ← will be truncated
  "null_fields": {"instruction": 0, "response": 3},
  "duplicate_samples": 12,
  "label_distribution": {"positive": 0.51, "negative": 0.49}  ← for classification
}
```

---

## Adapter Hot-Swap Architecture

```
FastAPI Server Start:
  → Load base model once into GPU (quantized)
  → Register all adapters from adapters/ directory
  → AdapterRegistry: Dict[str, str]  # name → adapter_path

Per Request:
  POST /generate {"adapter": "domain-qa-v1", "prompt": "..."}
    │
    ├─ AdapterRegistry.get("domain-qa-v1")
    │   → if not loaded: peft_model.load_adapter(path, adapter_name)
    │   → peft_model.set_adapter("domain-qa-v1")    ← O(1) operation
    │
    └─ model.generate(tokenized_prompt)
        → decode → return response

Memory implication:
  Base model (4-bit):  ~3.5 GB (shared, loaded once)
  Each LoRA adapter:   ~40 MB  (can load 100 adapters = ~4 GB extra)
  Total for 5 adapters: ~3.7 GB on GPU
```

---

## MLflow Experiment Structure

```
MLflow Tracking Server: http://localhost:5000

Experiment: llm-surgery

Run: domain-qa-v1
  Params:
    base_model: mistralai/Mistral-7B-Instruct-v0.2
    lora_r: 16
    lora_alpha: 32
    target_modules: q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj
    learning_rate: 2e-4
    num_epochs: 3
    batch_size: 4
    grad_accumulation: 4
    quantization: qlora_nf4
    task: instruction

  Metrics (logged per step):
    train/loss
    eval/loss
    eval/rouge_l
    eval/bertscore_f1
    train/learning_rate
    system/gpu_vram_gb

  Artifacts:
    adapter/                    ← LoRA adapter weights
    eval_results.json           ← per-sample evaluation output
    eval_report.html            ← visual comparison report
    data_quality_report.json
    training_args.json
```

---

## GGUF Export Flow

```
outputs/domain-qa-v1/adapter/   (LoRA adapter safetensors)
         │
         ▼
┌─────────────────────┐
│   Merger            │
│                     │
│  1. Load base model │  (float16, CPU)
│  2. Load adapter    │
│  3. merge_and_unload│  → merged weights (full model)
│  4. Save merged     │  → merged_model/
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   GGUF Exporter     │
│                     │
│  llama.cpp:         │
│  convert_hf_to_gguf │  → model_f16.gguf
│  quantize q4_k_m    │  → model_q4.gguf  (~4GB for 7B)
│  quantize q8_0      │  → model_q8.gguf  (~8GB for 7B)
└────────┬────────────┘
         │
         ▼
  exports/domain-qa-v1/
  ├─ model_q4.gguf     ← Deploy with Ollama or llama.cpp server
  └─ model_q8.gguf

  Ollama deploy:
  ollama create domain-qa-v1 -f Modelfile
  ollama run domain-qa-v1
```

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| SFTTrainer over custom training loop | Handles packing, gradient accumulation, eval loop, callbacks — less to maintain |
| Save adapter only (not merged model) | 40MB adapter vs 14GB merged — fast iteration, easy rollback |
| MLflow not W&B | Self-hostable, no account needed, works in air-gapped environments |
| Adapter hot-swap in serving | One GPU hosts many task-specific adapters — cost-efficient for multi-tenant scenarios |
| GGUF export as final stage | Enables CPU inference and Ollama deployment — broadens deployment targets |
| QLoRA double quantization | Reduces adapter weight memory from ~0.5GB to ~0.08GB at negligible accuracy cost |
| Structured eval comparison | Always compare fine-tuned against base on same test set — prevents overfitting blindspots |
