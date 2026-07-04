from typing import List, Dict, Any
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

def calculate_classification_metrics(predictions: List[str], references: List[str]) -> Dict[str, Any]:
    """
    Computes accuracy, precision, recall, F1, and confusion matrix.
    
    Args:
        predictions: List of model outputs.
        references: List of target values.
        
    Returns:
        Dict containing accuracy, F1, precision, recall, and list-formatted confusion matrix.
    """
    # Clean whitespace and strip strings to ensure strict comparison
    preds = [str(p).strip().lower() for p in predictions]
    refs = [str(r).strip().lower() for r in references]
    
    acc = accuracy_score(refs, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(refs, preds, average="macro", zero_division=0)
    
    try:
        cm = confusion_matrix(refs, preds)
        cm_list = cm.tolist()
    except Exception:
        cm_list = []
        
    return {
        "accuracy": round(acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm_list
    }
