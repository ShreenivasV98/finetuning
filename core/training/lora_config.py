import torch
from typing import Dict, Any, Optional
from peft import LoraConfig, TaskType
from transformers import BitsAndBytesConfig

def build_bnb_config(quant_params: Dict[str, Any]) -> Optional[BitsAndBytesConfig]:
    """
    Builds a BitsAndBytesConfig for QLoRA training if quantization is enabled.
    
    Args:
        quant_params: Quantization parameters from configuration.
        
    Returns:
        BitsAndBytesConfig or None.
    """
    load_in_4bit = quant_params.get("load_in_4bit", False)
    load_in_8bit = quant_params.get("load_in_8bit", False)
    
    if not load_in_4bit and not load_in_8bit:
        return None
        
    # Determine compute dtype
    compute_dtype_str = quant_params.get("bnb_4bit_compute_dtype", "float32")
    if compute_dtype_str == "bfloat16":
        compute_dtype = torch.bfloat16
    elif compute_dtype_str == "float16":
        compute_dtype = torch.float16
    else:
        compute_dtype = torch.float32

    return BitsAndBytesConfig(
        load_in_4bit=load_in_4bit,
        load_in_8bit=load_in_8bit,
        bnb_4bit_quant_type=quant_params.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=quant_params.get("bnb_4bit_use_double_quant", False)
    )

def build_lora_config(lora_params: Dict[str, Any]) -> LoraConfig:
    """
    Builds a LoraConfig for parameter-efficient adaptation.
    
    Args:
        lora_params: LoRA parameters from configuration.
        
    Returns:
        LoraConfig object.
    """
    task_type_str = lora_params.get("task_type", "CAUSAL_LM")
    try:
        task_type = TaskType[task_type_str]
    except KeyError:
        task_type = TaskType.CAUSAL_LM

    return LoraConfig(
        r=lora_params.get("r", 8),
        lora_alpha=lora_params.get("lora_alpha", 16),
        target_modules=lora_params.get("target_modules", ["q_proj", "v_proj"]),
        lora_dropout=lora_params.get("lora_dropout", 0.05),
        bias=lora_params.get("bias", "none"),
        task_type=task_type
    )
