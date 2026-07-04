import os
import json
from typing import Dict, Any, List
from datasets import Dataset

# Required fields per task for schema validation
REQUIRED_FIELDS = {
    "instruction": ["instruction", "response"],
    "classification": ["text", "label"],
    "ner": ["tokens", "labels"],
    "summarisation": ["document", "summary"],
    "code": ["prompt", "completion"],
    "domain_qa": ["question", "answer"]
}

def validate_dataset(dataset: Dataset, task: str, tokenizer: Any = None, max_seq_length: int = 512) -> Dict[str, Any]:
    """
    Validates dataset format and computes token/structural quality statistics.
    
    Args:
        dataset: The Dataset object to check.
        task: Target task name.
        tokenizer: Optional Hugging Face Tokenizer to count token statistics.
        max_seq_length: Configured max context length for warning triggers.
        
    Returns:
        A dictionary containing validation statistics and health report.
    """
    task = task.lower()
    if task not in REQUIRED_FIELDS:
        raise ValueError(f"Unsupported task: {task}. Must be one of {list(REQUIRED_FIELDS.keys())}")
        
    required = REQUIRED_FIELDS[task]
    features = list(dataset.features.keys())
    
    # Check for missing keys
    missing_fields = [f for f in required if f not in features]
    if missing_fields:
        raise ValueError(f"Dataset is missing required fields for task '{task}': {missing_fields}. Found fields: {features}")

    total_samples = len(dataset)
    null_counts = {f: 0 for f in required}
    duplicate_count = 0
    seen_texts = set()
    
    token_lengths = []
    exceeds_max_seq_len = 0
    label_distribution = {}

    for i in range(total_samples):
        sample = dataset[i]
        
        # 1. Null check
        is_valid = True
        for f in required:
            val = sample.get(f)
            if val is None or (isinstance(val, str) and not val.strip()):
                null_counts[f] += 1
                is_valid = False
                
        if not is_valid:
            continue
            
        # 2. Duplicate check (based on first required input text field)
        primary_key = required[0]
        primary_val = str(sample.get(primary_key, ""))
        if primary_val in seen_texts:
            duplicate_count += 1
        else:
            seen_texts.add(primary_val)
            
        # 3. Label distribution (only for classification)
        if task == "classification":
            lbl = str(sample.get("label"))
            label_distribution[lbl] = label_distribution.get(lbl, 0) + 1

        # 4. Tokenizer stats if tokenizer is supplied
        if tokenizer is not None:
            # Combine fields as they would be formatted
            # For simplicity, combine all values of required fields
            combined_text = " ".join([str(sample.get(f, "")) for f in required])
            tokens = tokenizer.encode(combined_text, add_special_tokens=False)
            num_tokens = len(tokens)
            token_lengths.append(num_tokens)
            if num_tokens > max_seq_length:
                exceeds_max_seq_len += 1

    # Format label distribution as percentages
    if label_distribution:
        total_lbl_samples = sum(label_distribution.values())
        label_distribution = {k: round(v / total_lbl_samples, 4) for k, v in label_distribution.items()}

    report = {
        "task": task,
        "total_samples": total_samples,
        "null_fields": null_counts,
        "duplicate_samples": duplicate_count,
        "label_distribution": label_distribution
    }

    if token_lengths:
        report.update({
            "avg_tokens": round(sum(token_lengths) / len(token_lengths), 2),
            "max_tokens": max(token_lengths),
            "min_tokens": min(token_lengths),
            "samples_exceeding_max_seq_length": exceeds_max_seq_len
        })
    else:
        report.update({
            "avg_tokens": 0,
            "max_tokens": 0,
            "min_tokens": 0,
            "samples_exceeding_max_seq_length": 0
        })

    return report
