import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def merge_adapter_and_base(base_model_path: str, adapter_path: str, output_path: str):
    """
    Merges LoRA adapter weights back into the base model's state dict
    and saves the merged parameters on CPU.
    """
    print(f"[*] Loading tokenizer for export: {base_model_path}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    
    print(f"[*] Loading base model: {base_model_path}")
    # Load on CPU in float32 for maximum compatibility
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.float32,
        device_map="cpu"
    )
    
    print(f"[*] Loading PEFT adapter: {adapter_path}")
    peft_model = PeftModel.from_pretrained(base_model, adapter_path)
    
    print("[*] Merging weights (merge_and_unload)...")
    merged_model = peft_model.merge_and_unload()
    
    print(f"[*] Saving merged model weights to: {output_path}")
    os.makedirs(output_path, exist_ok=True)
    merged_model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)
    print("[*] Weight merging completed successfully!")
