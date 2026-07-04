import os
import argparse
import json
from transformers import AutoTokenizer
from core.data.loader import load_raw_dataset
from core.data.validator import validate_dataset

def main():
    parser = argparse.ArgumentParser(description="LLM-Surgery: Validate dataset schemas.")
    parser.add_argument("--path", type=str, required=True, help="Path to processed dataset directory (containing train.jsonl).")
    parser.add_argument("--tokenizer", type=str, default="microsoft/Phi-3-mini-4k-instruct", help="HF tokenizer ID or path.")
    parser.add_argument("--task", type=str, default="instruction", help="Task type (instruction, classification, etc.).")
    parser.add_argument("--max_seq_length", type=int, default=512, help="Max sequence length context.")
    
    args = parser.parse_args()
    
    train_path = os.path.join(args.path, "train.jsonl")
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Missing train.jsonl in: {args.path}")
        
    print(f"[*] Loading training dataset split: {train_path}")
    dataset = load_raw_dataset(train_path)
    
    # Try loading tokenizer
    tokenizer = None
    try:
        print(f"[*] Instantiating tokenizer: {args.tokenizer}")
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    except Exception as e:
        print(f"[!] Warning: Tokenizer load failed ({e}). Proceeding without token counts.")
        
    print(f"[*] Validating schemas and calculating statistics for task: {args.task}")
    report = validate_dataset(dataset, args.task, tokenizer, args.max_seq_length)
    
    report_file = os.path.join(args.path, "data_quality_report.json")
    print(f"[*] Saving validation quality report to: {report_file}")
    with open(report_file, "w") as rf:
        json.dump(report, rf, indent=2)
        
    print("\n" + "=" * 45)
    print(" DATA QUALITY SUMMARY")
    print("=" * 45)
    print(f" Total Samples Checked: {report['total_samples']}")
    print(f" Duplicate Count:      {report['duplicate_samples']}")
    for field, nulls in report["null_fields"].items():
        print(f" Null fields [{field}]: {nulls}")
    if "avg_tokens" in report:
        print(f" Avg Prompt Tokens:    {report['avg_tokens']}")
        print(f" Max Prompt Tokens:    {report['max_tokens']}")
        print(f" Samples > Max Seq Len: {report['samples_exceeding_max_seq_length']}")
    print("=" * 45 + "\n")
    print("[*] Dataset schema validation complete!")

if __name__ == "__main__":
    main()
