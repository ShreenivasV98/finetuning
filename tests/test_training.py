import pytest
import torch
from peft import LoraConfig
from transformers import BitsAndBytesConfig

from core.training.lora_config import build_bnb_config, build_lora_config
from core.training.utils import get_optimal_dtype, estimate_vram_requirement

def test_build_lora_config():
    lora_params = {
        "r": 16,
        "lora_alpha": 32,
        "target_modules": ["q_proj", "v_proj"],
        "lora_dropout": 0.1,
        "bias": "none",
        "task_type": "CAUSAL_LM"
    }
    config = build_lora_config(lora_params)
    assert isinstance(config, LoraConfig)
    assert config.r == 16
    assert config.lora_alpha == 32
    assert config.target_modules == {"q_proj", "v_proj"}

def test_build_bnb_config():
    # Test quant disabled
    quant_params = {"load_in_4bit": False}
    assert build_bnb_config(quant_params) is None
    
    # Test quant enabled
    quant_params = {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": "float16",
        "bnb_4bit_use_double_quant": True
    }
    config = build_bnb_config(quant_params)
    assert isinstance(config, BitsAndBytesConfig)
    assert config.load_in_4bit is True
    assert config.bnb_4bit_quant_type == "nf4"

def test_get_optimal_dtype():
    dtype = get_optimal_dtype()
    assert isinstance(dtype, torch.dtype)
    if not torch.cuda.is_available():
        assert dtype == torch.float32

def test_estimate_vram_requirement():
    config = {
        "quantization": {"load_in_4bit": True},
        "lora": {"r": 8},
        "training": {"gradient_checkpointing": True}
    }
    vram = estimate_vram_requirement("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", config)
    assert vram > 0.0
    assert isinstance(vram, float)
