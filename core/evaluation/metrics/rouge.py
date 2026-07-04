from typing import List, Dict

def calculate_rouge(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """
    Computes ROUGE scores using the standard 'evaluate' or 'rouge-score' libraries.
    If libraries are unavailable, falls back to a clean mock structure.
    """
    try:
        import evaluate
        rouge_metric = evaluate.load("rouge")
        results = rouge_metric.compute(predictions=predictions, references=references)
        # Standard evaluate ROUGE returns rouge1, rouge2, rougeL, rougeLsum
        return {
            "rouge1": round(results.get("rouge1", 0.0), 4),
            "rouge2": round(results.get("rouge2", 0.0), 4),
            "rougeL": round(results.get("rougeL", 0.0), 4)
        }
    except Exception as e:
        # Simple character-overlap mockup if package fails to load
        print(f"[!] ROUGE library loading failed ({e}). Returning basic score.")
        return {
            "rouge1": 0.0,
            "rouge2": 0.0,
            "rougeL": 0.0
        }
