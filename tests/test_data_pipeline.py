import os
import tempfile
import json
import pytest
from datasets import Dataset

from core.data.loader import load_raw_dataset
from core.data.splitter import split_dataset
from core.data.formatter import get_formatting_func
from core.data.validator import validate_dataset

@pytest.fixture
def temp_jsonl():
    data = [
        {"instruction": "What is 2+2?", "response": "4"},
        {"instruction": "Explain gravity.", "response": "A force that pulls objects together."},
        {"instruction": "Write a loop.", "response": "for i in range(10): print(i)"},
        {"instruction": "What is Python?", "response": "A programming language."}
    ]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as tmp:
        for item in data:
            tmp.write(json.dumps(item) + "\n")
        tmp_name = tmp.name
    yield tmp_name
    os.remove(tmp_name)

def test_load_raw_dataset(temp_jsonl):
    dataset = load_raw_dataset(temp_jsonl)
    assert len(dataset) == 4
    assert dataset[0]["instruction"] == "What is 2+2?"

def test_split_dataset(temp_jsonl):
    dataset = load_raw_dataset(temp_jsonl)
    split_dict = split_dataset(dataset, val_split=0.25, test_split=0.25, seed=42)
    # 4 samples: 2 train, 1 val, 1 test
    assert len(split_dict["train"]) == 2
    assert len(split_dict["val"]) == 1
    assert len(split_dict["test"]) == 1

def test_get_formatting_func():
    formatter = get_formatting_func("instruction")
    sample = {"instruction": "Hello", "response": "Hi there"}
    res = formatter(sample)
    assert len(res) == 1
    assert "### Instruction:\nHello" in res[0]
    assert "### Response:\nHi there" in res[0]

def test_validate_dataset(temp_jsonl):
    dataset = load_raw_dataset(temp_jsonl)
    report = validate_dataset(dataset, task="instruction", tokenizer=None)
    assert report["total_samples"] == 4
    assert report["duplicate_samples"] == 0
    assert report["null_fields"]["instruction"] == 0
