import os
from typing import Optional
from datasets import load_dataset, Dataset

def load_raw_dataset(path_or_name: str, split: Optional[str] = None) -> Dataset:
    """
    Loads dataset from either local path (jsonl or csv) or HuggingFace Hub.
    
    Args:
        path_or_name: Path to a local file or dataset name on HF Hub.
        split: Optional split name (e.g. 'train', 'test').
        
    Returns:
        A Dataset object.
    """
    if os.path.exists(path_or_name):
        ext = os.path.splitext(path_or_name)[1].lower()
        if ext == ".jsonl":
            return load_dataset("json", data_files=path_or_name, split=split or "train")
        elif ext == ".csv":
            return load_dataset("csv", data_files=path_or_name, split=split or "train")
        elif ext == ".json":
            return load_dataset("json", data_files=path_or_name, split=split or "train")
        else:
            raise ValueError(f"Unsupported file format: {ext}. Only .jsonl, .json, and .csv are supported.")
    else:
        # Load from HF Hub
        return load_dataset(path_or_name, split=split)
