import os
import json
import time
import torch
from typing import Dict, Any, List, Optional
from tqdm import tqdm

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from core.data.loader import load_raw_dataset
from core.evaluation.metrics.rouge import calculate_rouge
from core.evaluation.metrics.bertscore import calculate_bertscore
from core.evaluation.metrics.classification import calculate_classification_metrics
from core.evaluation.metrics.code import calculate_code_metrics
import mlflow

def run_generation(
    model: Any, 
    tokenizer: Any, 
    dataset: List[Dict[str, Any]], 
    input_field: str, 
    max_new_tokens: int = 128
) -> tuple:
    """
    Runs generation loop over a dataset and records latency.
    """
    predictions = []
    latencies = []
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    for sample in tqdm(dataset, desc="Generating responses"):
        prompt = sample.get(input_field, "")
        
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        
        start_time = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id
            )
        latency = time.perf_counter() - start_time
        
        # Decode only the generated tokens
        input_len = inputs["input_ids"].shape[1]
        gen_tokens = outputs[0][input_len:]
        decoded = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        
        predictions.append(decoded)
        latencies.append(latency)
        
    return predictions, latencies

def evaluate_model(
    adapter_path: str,
    base_model: str,
    test_data: str,
    task: str,
    max_samples: int = 50,
    max_new_tokens: int = 128,
    tracking_uri: str = "http://localhost:5000",
    experiment_name: str = "llm-surgery-eval"
) -> Dict[str, Any]:
    """
    Loads base model, computes metrics. Then loads adapter, computes metrics.
    Compares the two outputs and returns a combined evaluation report.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. Load dataset
    raw_test = load_raw_dataset(test_data)
    # Subset if dataset is large to prevent CPU bottlenecking
    max_samples = min(max_samples, len(raw_test))
    test_samples = [raw_test[i] for i in range(max_samples)]

    # Map tasks to fields
    task = task.lower()
    if task == "instruction":
        input_f, ref_f = "instruction", "response"
    elif task == "classification":
        input_f, ref_f = "text", "label"
    elif task == "summarisation":
        input_f, ref_f = "document", "summary"
    elif task == "code":
        input_f, ref_f = "prompt", "completion"
    elif task == "domain_qa":
        input_f, ref_f = "question", "answer"
    else:
        # Default
        input_f, ref_f = list(raw_test.features.keys())[0], list(raw_test.features.keys())[1]

    references = [s.get(ref_f, "") for s in test_samples]

    # Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. Base Model Generation
    print(f"[*] Loading Base Model: {base_model}...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float32 if device == "cpu" else torch.float16,
        device_map=device
    )
    
    print("[*] Running base model evaluation...")
    base_preds, base_lats = run_generation(model, tokenizer, test_samples, input_f, max_new_tokens)

    # 3. Adapter Generation
    print(f"[*] Attaching PEFT Adapter from: {adapter_path}...")
    model = PeftModel.from_pretrained(model, adapter_path)
    
    print("[*] Running fine-tuned model evaluation...")
    ft_preds, ft_lats = run_generation(model, tokenizer, test_samples, input_f, max_new_tokens)

    # 4. Metric Calculations
    def get_metrics(preds, refs):
        if task == "instruction" or task == "summarisation" or task == "domain_qa":
            rouge = calculate_rouge(preds, refs)
            bert = calculate_bertscore(preds, refs)
            return {**rouge, **bert}
        elif task == "classification":
            return calculate_classification_metrics(preds, refs)
        elif task == "code":
            return calculate_code_metrics(preds, refs)
        else:
            # Fallback
            return calculate_rouge(preds, refs)

    base_metrics = get_metrics(base_preds, references)
    ft_metrics = get_metrics(ft_preds, references)

    # Latency stats
    def latency_stats(lats):
        lats_sorted = sorted(lats)
        n = len(lats)
        return {
            "p50": round(lats_sorted[int(n * 0.5)] * 1000, 2), # ms
            "p95": round(lats_sorted[int(n * 0.95)] * 1000, 2), # ms
            "avg": round((sum(lats) / n) * 1000, 2)
        }

    base_lat_stats = latency_stats(base_lats)
    ft_lat_stats = latency_stats(ft_lats)

    # Log to MLflow
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    
    with mlflow.start_run():
        mlflow.log_params({
            "eval_samples": max_samples,
            "base_model": base_model,
            "task": task,
            "adapter_path": adapter_path
        })
        
        # Log base vs fine-tuned metrics
        for k, v in base_metrics.items():
            if isinstance(v, (int, float)):
                mlflow.log_metric(f"base_{k}", v)
        for k, v in ft_metrics.items():
            if isinstance(v, (int, float)):
                mlflow.log_metric(f"ft_{k}", v)
                
        # Log latency
        mlflow.log_metric("base_latency_p50_ms", base_lat_stats["p50"])
        mlflow.log_metric("ft_latency_p50_ms", ft_lat_stats["p50"])

    # Compile structure
    report = {
        "experiment": experiment_name,
        "task": task,
        "samples_evaluated": max_samples,
        "metrics": {
            "base": base_metrics,
            "fine_tuned": ft_metrics
        },
        "latency_ms": {
            "base": base_lat_stats,
            "fine_tuned": ft_lat_stats
        },
        "samples": [
            {
                "prompt": test_samples[idx].get(input_f, ""),
                "ground_truth": references[idx],
                "base_response": base_preds[idx],
                "ft_response": ft_preds[idx]
            } for idx in range(max_samples)
        ]
    }

    return report
