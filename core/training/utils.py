import torch
import psutil
from typing import Dict, Any

def get_optimal_dtype() -> torch.dtype:
    """
    Selects the optimal torch dtype depending on the available device.
    For GPU: bfloat16 (if supported) or float16.
    For CPU: float32 (highly recommended for stability).
    """
    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32

def estimate_vram_requirement(model_name: str, config: Dict[str, Any]) -> float:
    """
    Estimates the VRAM or CPU RAM required for model fine-tuning.
    This helps prevent Out Of Memory crashes before launching training.
    
    Returns:
        Estimated RAM/VRAM in GB.
    """
    # Simple rule-of-thumb estimator based on parameter count.
    # 8B parameters at FP32 = 32GB, FP16 = 16GB, INT8 = 8GB, INT4 = 4GB.
    
    # Try to guess size from model name (8b, 7b, 3b, etc.)
    param_size_billions = 7.0 # Default fallback
    name_lower = model_name.lower()
    if "8b" in name_lower:
        param_size_billions = 8.0
    elif "7b" in name_lower:
        param_size_billions = 7.0
    elif "3b" in name_lower or "mini" in name_lower:
        param_size_billions = 3.8
    elif "1b" in name_lower:
        param_size_billions = 1.0
        
    quant_config = config.get("quantization", {})
    load_in_4bit = quant_config.get("load_in_4bit", False)
    load_in_8bit = quant_config.get("load_in_8bit", False)
    
    if load_in_4bit:
        bytes_per_param = 0.5
    elif load_in_8bit:
        bytes_per_param = 1.0
    else:
        # Check dtype setting
        dtype_str = config.get("model", {}).get("torch_dtype", "float32")
        if "16" in dtype_str:
            bytes_per_param = 2.0
        else:
            bytes_per_param = 4.0
            
    # Base model size
    base_size_gb = param_size_billions * bytes_per_param
    
    # Training multiplier (gradients, optimizer states, activations)
    # LoRA keeps weights frozen, so gradients/optimizer are only for adapter.
    # Activation memory depends on sequence length and batch size.
    lora_params = config.get("lora", {})
    r = lora_params.get("r", 8)
    # Ratio of target modules
    adapter_overhead = 0.1 * (r / 8) # minor overhead
    
    # Gradient checkpointing reduces activation memory
    grad_checkpointing = config.get("training", {}).get("gradient_checkpointing", True)
    activation_multiplier = 1.2 if grad_checkpointing else 2.5
    
    estimated_total = (base_size_gb * (1 + adapter_overhead)) + activation_multiplier
    return round(estimated_total, 2)
