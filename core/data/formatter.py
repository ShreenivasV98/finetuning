from typing import Callable, Dict, Any, List

def format_instruction(sample: Dict[str, Any]) -> str:
    """Format for instruction following."""
    instruction = sample.get("instruction", "")
    response = sample.get("response", "")
    return f"### Instruction:\n{instruction}\n\n### Response:\n{response}"

def format_classification(sample: Dict[str, Any]) -> str:
    """Format for text classification."""
    text = sample.get("text", "")
    label = sample.get("label", "")
    return f"### Text:\n{text}\n\n### Label:\n{label}"

def format_ner(sample: Dict[str, Any]) -> str:
    """Format for Named Entity Recognition (NER)."""
    tokens = sample.get("tokens", [])
    labels = sample.get("labels", [])
    token_str = " ".join([str(t) for t in tokens])
    label_str = ", ".join([f"{t}:{l}" for t, l in zip(tokens, labels)])
    return f"### Tokens:\n{token_str}\n\n### Entities:\n{label_str}"

def format_summarisation(sample: Dict[str, Any]) -> str:
    """Format for summarization."""
    document = sample.get("document", "")
    summary = sample.get("summary", "")
    return f"### Document:\n{document}\n\n### Summary:\n{summary}"

def format_code(sample: Dict[str, Any]) -> str:
    """Format for code generation."""
    prompt = sample.get("prompt", "")
    completion = sample.get("completion", "")
    return f"### Prompt:\n{prompt}\n\n### Code:\n{completion}"

def format_domain_qa(sample: Dict[str, Any]) -> str:
    """Format for Domain Q&A."""
    question = sample.get("question", "")
    answer = sample.get("answer", "")
    return f"### Question:\n{question}\n\n### Answer:\n{answer}"

TASK_FORMATTERS: Dict[str, Callable[[Dict[str, Any]], str]] = {
    "instruction": format_instruction,
    "classification": format_classification,
    "ner": format_ner,
    "summarisation": format_summarisation,
    "code": format_code,
    "domain_qa": format_domain_qa
}

def get_formatting_func(task: str) -> Callable[[Any], List[str]]:
    """
    Returns a formatting function that receives a batch/examples and maps them 
    to a list of strings, compatible with Hugging Face SFTTrainer's formatting_func.
    """
    formatter = TASK_FORMATTERS.get(task.lower())
    if not formatter:
        raise ValueError(f"Unknown task: {task}. Available tasks: {list(TASK_FORMATTERS.keys())}")
        
    def formatting_func(examples: Any) -> List[str]:
        # SFTTrainer formatting_func can receive a batch (dict of lists) or a single example
        outputs = []
        if isinstance(examples, dict):
            # Find the length of the list of values
            keys = list(examples.keys())
            if not keys:
                return []
            first_key = keys[0]
            num_samples = len(examples[first_key])
            for i in range(num_samples):
                single_example = {k: examples[k][i] for k in keys}
                outputs.append(formatter(single_example))
        else:
            outputs.append(formatter(examples))
        return outputs
        
    return formatting_func
