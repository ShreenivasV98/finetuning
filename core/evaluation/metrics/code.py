import math
from typing import List, Dict, Any, Callable

def calculate_pass_at_k(n: int, c: int, k: int) -> float:
    """
    Computes standard pass@k score.
    n: total generated samples per prompt
    c: number of correct samples (passing unit tests)
    k: target subset size
    """
    if n - c < k:
        return 1.0
    else:
        return 1.0 - math.comb(n - c, k) / math.comb(n, k)

def calculate_code_metrics(predictions: List[str], references: List[str], test_runners: List[Callable[[str], bool]] = None) -> Dict[str, Any]:
    """
    Computes CodeBLEU (mock placeholder or regex AST check) and pass@1.
    
    Args:
        predictions: List of generated codes.
        references: List of reference codes.
        test_runners: Optional list of test check functions.
    """
    total = len(predictions)
    if total == 0:
        return {"code_exact_match": 0.0, "pass_at_1": 0.0, "code_bleu": 0.0}

    # 1. Calculate Exact Match
    exact_matches = sum(1 for p, r in zip(predictions, references) if p.strip() == r.strip())
    exact_match_ratio = exact_matches / total
    
    # 2. Mock CodeBLEU (Syntactic similarity fallback)
    # In a real setup, CodeBLEU leverages AST parses.
    # We do a basic token overlap check as fallback.
    token_overlaps = []
    for p, r in zip(predictions, references):
        p_tokens = set(p.split())
        r_tokens = set(r.split())
        if not r_tokens:
            token_overlaps.append(0.0)
            continue
        overlap = len(p_tokens.intersection(r_tokens)) / len(p_tokens.union(r_tokens))
        token_overlaps.append(overlap)
    
    avg_code_bleu = sum(token_overlaps) / len(token_overlaps) if token_overlaps else 0.0
    
    # 3. Pass@1 (uses test runners or falls back to exact match)
    passed = 0
    if test_runners and len(test_runners) == total:
        passed = sum(1 for idx, p in enumerate(predictions) if test_runners[idx](p))
    else:
        passed = exact_matches

    pass_at_1 = passed / total
    
    return {
        "code_exact_match": round(exact_match_ratio, 4),
        "pass_at_1": round(pass_at_1, 4),
        "code_bleu": round(avg_code_bleu, 4)
    }
