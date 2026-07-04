import os
import torch
from typing import Dict, List, Optional
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

class AdapterRegistry:
    """
    Manages loading a single base model and hot-swapping multiple 
    LoRA/QLoRA adapters dynamically per request.
    """
    def __init__(self, base_model_id: str, device: str = "cpu"):
        self.base_model_id = base_model_id
        self.device = device
        
        print(f"[*] Serving Layer: Loading base model {base_model_id} on {device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=torch.float32 if device == "cpu" else torch.float16,
            device_map=device
        )
        
        # This will wrap base_model once the first adapter is registered
        self.peft_model: Optional[PeftModel] = None
        self.active_adapter: Optional[str] = None
        
        # Maps adapter_name -> local_path
        self.registered_adapters: Dict[str, str] = {}
        # Tracks which adapters have actually been loaded into memory (into peft_model)
        self.loaded_adapters: List[str] = []

    def register_adapter(self, name: str, path: str):
        """Registers a name to an adapter path on disk."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Adapter path does not exist: {path}")
        self.registered_adapters[name] = path
        print(f"[*] Registered adapter '{name}' at path: {path}")

    def load_adapter_into_memory(self, name: str):
        """Loads weights from disk into the PeftModel memory cache."""
        if name not in self.registered_adapters:
            raise ValueError(f"Adapter '{name}' is not registered. Call register_adapter first.")
            
        path = self.registered_adapters[name]
        
        if self.peft_model is None:
            # Initialize PeftModel container on top of base model with the first adapter
            print(f"[*] Instantiating PeftModel with first adapter: {name}")
            self.peft_model = PeftModel.from_pretrained(
                self.base_model, 
                path, 
                adapter_name=name
            )
        else:
            # Load additional adapter weights into the existing container
            print(f"[*] Loading additional adapter weights into container: {name}")
            self.peft_model.load_adapter(path, adapter_name=name)
            
        self.loaded_adapters.append(name)

    def set_adapter(self, name: Optional[str]) -> bool:
        """
        Sets the active adapter. If name is None, it disables adapters 
        to run inference on the raw base model.
        """
        if not name:
            self.active_adapter = None
            print("[*] Base model selected (all adapters disabled).")
            return True
            
        if name not in self.registered_adapters:
            raise ValueError(f"Adapter '{name}' is not registered.")
            
        if name not in self.loaded_adapters:
            self.load_adapter_into_memory(name)
            
        self.peft_model.set_adapter(name)
        self.active_adapter = name
        print(f"[*] Active adapter switched to: {name}")
        return True

    def get_model_and_tokenizer(self):
        """Returns the active model container and tokenizer."""
        # If no adapter is active or peft_model has not been initialized yet, return base_model
        if self.active_adapter is None or self.peft_model is None:
            return self.base_model, self.tokenizer
        return self.peft_model, self.tokenizer

    def list_adapters(self) -> Dict[str, Any]:
        """Returns metadata about registered and loaded adapters."""
        return {
            "base_model": self.base_model_id,
            "active_adapter": self.active_adapter,
            "registered_adapters": self.registered_adapters,
            "loaded_in_memory": self.loaded_adapters
        }
