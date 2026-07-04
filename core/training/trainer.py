import os
import yaml
import torch
import warnings
from typing import Dict, Any, Optional

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    EarlyStoppingCallback
)
from peft import get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

from core.data.loader import load_raw_dataset
from core.data.formatter import get_formatting_func
from core.data.validator import validate_dataset
from core.data.splitter import split_dataset
from core.training.lora_config import build_bnb_config, build_lora_config
from core.training.callbacks import get_custom_callbacks
from core.training.utils import get_optimal_dtype, estimate_vram_requirement

def train_model(config_path: str, experiment_name: Optional[str] = None):
    """
    Main training pipeline execution. Loads config, pre-processes datasets, 
    prepares models, runs supervised fine-tuning (SFT), and exports adapters.
    """
    # 1. Load config
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    # Extract settings
    model_cfg = config.get("model", {})
    quant_cfg = config.get("quantization", {})
    lora_cfg = config.get("lora", {})
    train_cfg = config.get("training", {})
    data_cfg = config.get("data", {})
    mlflow_cfg = config.get("mlflow", {})
    
    experiment_name = experiment_name or mlflow_cfg.get("experiment_name", "llm-surgery-default")
    
    # 2. Setup Device & Type
    device_map = model_cfg.get("device_map", "auto")
    if device_map == "cpu" or not torch.cuda.is_available():
        device_map = "cpu"
        # BitsAndBytes quantization is not supported on CPU out-of-the-box
        if quant_cfg.get("load_in_4bit", False) or quant_cfg.get("load_in_8bit", False):
            warnings.warn("Quantization requested, but executing on CPU. Automatically disabling quantization.")
            quant_cfg["load_in_4bit"] = False
            quant_cfg["load_in_8bit"] = False
            
    dtype_str = model_cfg.get("torch_dtype", "float32")
    if dtype_str == "bfloat16":
        torch_dtype = torch.bfloat16
    elif dtype_str == "float16":
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32
        
    # Estimate VRAM/RAM
    est_ram = estimate_vram_requirement(model_cfg["base_model"], config)
    print(f"[*] Estimated memory required for run: {est_ram} GB")

    # 3. Load Tokenizer & Model
    print(f"[*] Loading tokenizer: {model_cfg['tokenizer']}")
    tokenizer = AutoTokenizer.from_pretrained(model_cfg["tokenizer"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    print(f"[*] Loading model: {model_cfg['base_model']}")
    bnb_config = build_bnb_config(quant_cfg)
    
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["base_model"],
        quantization_config=bnb_config,
        torch_dtype=torch_dtype,
        device_map=device_map
    )
    
    # Prepare model for PEFT training
    if bnb_config is not None:
        model = prepare_model_for_kbit_training(model)
        
    lora_config = build_lora_config(lora_cfg)
    model = get_peft_model(model, lora_config)
    print("[*] LoRA adapter attached. Trainable parameters:")
    model.print_trainable_parameters()

    # 4. Data Preparation
    print(f"[*] Loading datasets from: {data_cfg['train_path']}")
    train_dataset = load_raw_dataset(data_cfg["train_path"])
    
    # Pre-flight quality report
    print("[*] Validating training dataset schema...")
    val_report = validate_dataset(train_dataset, data_cfg["task"], tokenizer, train_cfg.get("max_seq_length", 512))
    print(f"[*] Validation report: {val_report}")
    
    # Save validation report
    output_dir = train_cfg.get("output_dir", "outputs/")
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "data_quality_report.json"), "w") as rf:
        json.dump(val_report, rf, indent=2)

    # Load / Split Validation set
    if "val_path" in data_cfg and os.path.exists(data_cfg["val_path"]):
        val_dataset = load_raw_dataset(data_cfg["val_path"])
    else:
        print("[*] Validation dataset path missing or invalid. Splitting train dataset.")
        split_dict = split_dataset(train_dataset, val_split=0.1, test_split=0.0)
        train_dataset = split_dict["train"]
        val_dataset = split_dict["val"]

    formatting_func = get_formatting_func(data_cfg["task"])

    # 5. Training Arguments
    training_args = TrainingArguments(
        output_dir=os.path.join(output_dir, experiment_name),
        num_train_epochs=train_cfg.get("num_train_epochs", 1),
        per_device_train_batch_size=train_cfg.get("per_device_train_batch_size", 1),
        per_device_eval_batch_size=train_cfg.get("per_device_train_batch_size", 1),
        gradient_accumulation_steps=train_cfg.get("gradient_accumulation_steps", 4),
        gradient_checkpointing=train_cfg.get("gradient_checkpointing", True),
        learning_rate=float(train_cfg.get("learning_rate", 2e-4)),
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=train_cfg.get("warmup_ratio", 0.03),
        weight_decay=train_cfg.get("weight_decay", 0.001),
        fp16=train_cfg.get("fp16", False),
        bf16=train_cfg.get("bf16", False),
        logging_steps=train_cfg.get("logging_steps", 10),
        evaluation_strategy="steps" if val_dataset is not None else "no",
        eval_steps=train_cfg.get("eval_steps", 100),
        save_steps=train_cfg.get("save_steps", 100),
        save_total_limit=train_cfg.get("save_total_limit", 1),
        load_best_model_at_end=train_cfg.get("load_best_model_at_end", False),
        report_to="none" # We will handle logging via custom MLflow callbacks
    )

    # 6. SFTTrainer Execution
    callbacks = get_custom_callbacks(
        experiment_name=experiment_name,
        tracking_uri=mlflow_cfg.get("tracking_uri", "http://localhost:5000"),
        extra_params={
            "task": data_cfg["task"],
            "base_model": model_cfg["base_model"],
            "lora_r": lora_cfg.get("r"),
            "lora_alpha": lora_cfg.get("lora_alpha")
        }
    )
    
    if train_cfg.get("load_best_model_at_end", False):
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=3))

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        args=training_args,
        formatting_func=formatting_func,
        max_seq_length=train_cfg.get("max_seq_length", 512),
        packing=train_cfg.get("packing", False),
        callbacks=callbacks
    )

    print("[*] Starting model training...")
    trainer.train()
    
    # Save only the adapter model weights
    adapter_save_path = os.path.join(output_dir, experiment_name, "adapter")
    print(f"[*] Saving adapter weights to: {adapter_save_path}")
    trainer.save_model(adapter_save_path)
    
    print("[*] Training completed successfully!")
