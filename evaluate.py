import os
import argparse
import sys
import json
from core.evaluation.evaluator import evaluate_model
from core.evaluation.report import generate_eval_report

def main():
    parser = argparse.ArgumentParser(description="LLM-Surgery: Dual Baseline vs Adapter Evaluator")
    parser.add_argument("--adapter_path", type=str, required=True, help="Path to LoRA adapter weights.")
    parser.add_argument("--base_model", type=str, required=True, help="HF hub or local model name of the baseline model.")
    parser.add_argument("--test_data", type=str, required=True, help="Path to JSONL/CSV test dataset.")
    parser.add_argument("--task", type=str, required=True, help="Task type (instruction, classification, etc.).")
    parser.add_argument("--max_samples", type=int, default=50, help="Maximum samples to evaluate (to prevent CPU overhead).")
    parser.add_argument("--max_new_tokens", type=int, default=128, help="Max new tokens to generate per response.")
    parser.add_argument("--report_output", type=str, default="outputs/eval_report.html", help="Path to output HTML report.")
    parser.add_argument("--experiment_name", type=str, default="llm-surgery-eval", help="MLflow experiment logging name.")
    
    args = parser.parse_args()
    
    try:
        print("[*] Launching Evaluation Pipeline...")
        report = evaluate_model(
            adapter_path=args.adapter_path,
            base_model=args.base_model,
            test_data=args.test_data,
            task=args.task,
            max_samples=args.max_samples,
            max_new_tokens=args.max_new_tokens,
            experiment_name=args.experiment_name
        )
        
        # Save raw JSON evaluation metrics
        output_dir = os.path.dirname(args.report_output)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            
        json_output = args.report_output.replace(".html", "_results.json")
        print(f"[*] Saving raw evaluation results to: {json_output}")
        with open(json_output, "w") as jf:
            json.dump(report, jf, indent=2)
            
        # Compile visual HTML page and output statistics
        generate_eval_report(report, args.report_output)
        print("[*] Evaluation workflow completed successfully!")
        
    except Exception as e:
        print(f"[!] Critical failure during evaluation: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
