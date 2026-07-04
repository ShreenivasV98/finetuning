from typing import List, Dict

def calculate_bertscore(predictions: List[str], references: List[str], lang: str = "en") -> Dict[str, float]:
    """
    Computes BERTScore semantic similarities.
    """
    try:
        import evaluate
        bertscore_metric = evaluate.load("bertscore")
        results = bertscore_metric.compute(predictions=predictions, references=references, lang=lang)
        # Returns list of precision, recall, f1
        f1_list = results.get("f1", [])
        avg_f1 = sum(f1_list) / len(f1_list) if f1_list else 0.0
        return {
            "bertscore_f1": round(avg_f1, 4)
        }
    except Exception as e:
        print(f"[!] BERTScore library loading failed ({e}). Returning baseline.")
        return {
            "bertscore_f1": 0.0
        }
