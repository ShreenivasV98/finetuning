# LLM-Surgery 🔬

> **Production-grade LoRA/QLoRA fine-tuning framework for task-specific LLM adaptation — with experiment tracking, evaluation, GGUF export, and a FastAPI inference server supporting dynamic hot-swapping.**  
> Fine-tune once. Evaluate comparison metrics. Ship anywhere (CPU/GPU).

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A5%97-Transformers-yellow)](https://huggingface.co/)
[![PEFT](https://img.shields.io/badge/PEFT-LoRA%2FQLoRA-blue)](https://github.com/huggingface/peft)

---

## 🏗️ Architecture Overview

The system consists of four independent pipeline stages, configurable via YAML files, and tracked inside MLflow:

```mermaid
graph TD
    %% Styling
    classDef default fill:#111827,stroke:#1f2937,color:#f3f4f6;
    classDef highlight fill:#6366f1,stroke:#818cf8,color:#ffffff;
    classDef success fill:#065f46,stroke:#059669,color:#ffffff;
    classDef accent fill:#1e1b4b,stroke:#4338ca,color:#f3f4f6;

    %% Data Pipeline
    subgraph Data Pipeline
        Raw[Raw Dataset JSONL/CSV] --> Loader[Data Loader]
        Loader --> Formatter[Task Formatters]
        Formatter --> Validator[Pre-flight Validation]
        Validator --> Splitter[Train/Val/Test Splitter]
        Splitter --> Outputs[train.jsonl / val.jsonl / test.jsonl]
    end

    %% Training Pipeline
    subgraph Training Pipeline
        Outputs --> Trainer[SFTTrainer Wrapper]
        BaseModel[Base LLM deepseek-r1 / phi-3] --> Quant[BitsAndBytes Fallback]
        Quant --> LoRA[PEFT LoRA Config]
        LoRA --> Trainer
        Trainer --> Save[LoRA Adapter Weights]
        Trainer --> MLflow[MLflow Tracker]
    end

    %% Evaluation Pipeline
    subgraph Evaluation Pipeline
        Save --> Eval[Dual Evaluator]
        BaseModel --> Eval
        Outputs -->|test.jsonl| Eval
        Eval --> HTML[Visual HTML Report]
        Eval --> RawMetrics[eval_results.json]
    end

    %% Serving Layer
    subgraph Serving Layer
        BaseModel --> API[FastAPI Server]
        Save -->|AdapterRegistry| API
        API -->|Dynamic Swapping| Generate[POST /generate]
        API --> Prometheus[Prometheus Metrics]
    end

    class Raw,BaseModel highlight;
    class Save success;
    class API accent;
```

---

## ⚡ Features

- **CPU & GPU Agnostic**: Gracefully falls back to Float32 CPU execution and disables BitsAndBytes quantization when running without CUDA.
- **DeepSeek-R1 (8B) & Phi-3 Ready**: Configured targeting modules for standard LLama and Phi model architectures.
- **Dynamic Adapter serving**: FastAPI server hosts one base model in memory and swaps LoRA adapters per request in O(1) time.
- **Automatic evaluation comparison**: Generates dual-inference reports comparing baseline models against fine-tuned adapters on standard NLP benchmarks (ROUGE, BERTScore, accuracy, CodeBLEU).
- **Comprehensive metrics**: Tracks validation logs, hardware memory footprint (GPU VRAM / CPU RAM), and throughput metrics inside MLflow and Prometheus.

---

## 📂 Repository Directory Tree

```
llm-surgery/
├── train.py                         # Main training entrypoint
├── evaluate.py                      # Evaluation entrypoint
│
├── requirements.txt                 # Packages list
├── Dockerfile.train                 # CPU-based training container
├── Dockerfile.serve                 # CPU-based serving container
├── docker-compose.yml               # Service orchestrator (FastAPI + MLflow)
│
├── configs/
│   ├── base_config.yaml             # Baseline settings template
│   ├── qlora_deepseek_8b.yaml       # Configuration optimized for DeepSeek-R1 Distill (CPU friendly)
│   └── lora_phi3_mini.yaml          # Config for Phi-3-mini
│
├── core/
│   ├── data/
│   │   ├── loader.py                # File loaders (JSONL / CSV / HF Hub)
│   │   ├── formatter.py             # Prompt template formatters per task
│   │   ├── validator.py             # Pre-flight schema validation
│   │   └── splitter.py              # Train/Val/Test splitter
│   │
│   ├── training/
│   │   ├── trainer.py               # SFTTrainer executor
│   │   ├── lora_config.py           # PEFT and Quantization builders
│   │   ├── callbacks.py             # MLflow metrics and hardware tracking
│   │   └── utils.py                 # RAM estimator and optimal dtype selection
│   │
│   ├── evaluation/
│   │   ├── evaluator.py             # Side-by-side inference evaluator
│   │   ├── report.py                # Visual HTML and console report generator
│   │   └── metrics/                 # ROUGE, BERTScore, Classification, & Code metrics
│   │
│   └── export/
│       ├── merger.py                # Weight merger (LoRA -> Base)
│       └── gguf_exporter.py         # llama.cpp GGUF converter wrapper
│
├── api/
│   ├── main.py                      # FastAPI routes definition
│   ├── adapter_registry.py          # Dynamic adapter swapping cache
│   ├── models.py                    # Request/Response validation schemas
│   └── middleware.py                # Prometheus latency/throughput logs
│
├── scripts/
│   ├── prepare_dataset.py           # Preprocesses and splits raw data
│   ├── validate_dataset.py          # Checks schemas and outputs data report
│   └── export_gguf.py               # Merges and quantizes to GGUF binaries
│
└── tests/                           # Pytest unit testing suite
```

---

## 🚀 Getting Started

### 1. Installation
Clone the repository and install the dependencies:
```bash
git clone https://github.com/your-username/llm-surgery.git
cd llm-surgery
pip install -r requirements.txt
```

### 2. Prepare and Validate Dataset
Format and split your raw dataset (supporting instruction, classification, ner, summarisation, code, and domain_qa tasks):
```bash
# Split dataset
python scripts/prepare_dataset.py \
  --input data/raw/my_dataset.jsonl \
  --task instruction \
  --output data/processed/ \
  --val_split 0.1 \
  --test_split 0.1

# Generate quality validation report
python scripts/validate_dataset.py \
  --path data/processed/ \
  --task instruction
```

### 3. Run Fine-Tuning
Launch training using a configuration file. The trainer will automatically check hardware limits and select appropriate precision (e.g. CPU Float32):
```bash
python train.py --config configs/qlora_deepseek_8b.yaml --experiment_name "deepseek-qa-v1"
```

### 4. Run Evaluation
Assess the performance of the fine-tuned adapter compared to the base model on your test dataset split:
```bash
python evaluate.py \
  --adapter_path outputs/deepseek-qa-v1/adapter/ \
  --base_model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --test_data data/processed/test.jsonl \
  --task instruction \
  --max_samples 50 \
  --report_output outputs/eval_report.html
```

---

## 🌐 FastAPI Serving & Hot-Swapping

### Start Serving Server
Launch the server to host the base model:
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### Serve with Adapter Swapping
Send a request specifying the desired adapter. The server swaps adapter parameters dynamically in memory:
```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "### Instruction:\\nExplain backpropagation in one sentence.\\n\\n### Response:",
    "adapter": "deepseek-qa-v1",
    "max_new_tokens": 128,
    "temperature": 0.7
  }'
```

### Fetch Serving Telemetry
Monitor server traffic, request latencies, and adapter swaps at:
```bash
curl http://localhost:8000/metrics
```

---

## 🧪 Running Unit Tests
Validate pipeline elements and code integrity locally:
```bash
pytest tests/
```

---

## 📜 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
