import os
import psutil
import torch
from transformers import TrainerCallback, TrainingArguments, TrainerState, TrainerControl
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
import mlflow

class MLflowLoggerCallback(TrainerCallback):
    """
    Custom callback to log custom metrics and artifacts to MLflow during training.
    """
    def __init__(self, experiment_name: str, tracking_uri: str, extra_params: dict = None):
        super().__init__()
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri
        self.extra_params = extra_params or {}
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)
        
    def on_train_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if not mlflow.active_run():
            mlflow.start_run()
        
        # Log training arguments & config params
        mlflow.log_params(args.to_dict())
        if self.extra_params:
            mlflow.log_params(self.extra_params)

    def on_log(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, logs=None, **kwargs):
        if logs and mlflow.active_run():
            # Extract standard metrics
            for k, v in logs.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(k, v, step=state.global_step)
            
            # Log hardware stats
            if torch.cuda.is_available():
                vram_used = torch.cuda.max_memory_allocated() / (1024 ** 3) # GB
                mlflow.log_metric("system/gpu_vram_gb", round(vram_used, 2), step=state.global_step)
            else:
                cpu_mem_used = psutil.virtual_memory().used / (1024 ** 3) # GB
                mlflow.log_metric("system/cpu_ram_gb", round(cpu_mem_used, 2), step=state.global_step)

    def on_train_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if mlflow.active_run():
            mlflow.end_run()


class CheckpointCleanupCallback(TrainerCallback):
    """
    Callback that cleans up intermediate model checkpoints if save_total_limit is reached,
    ensuring only best/last checkpoints remain on disk.
    """
    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        # We can implement custom checkpoint management here if needed,
        # but HF's standard save_total_limit usually handles basic cleanup.
        pass

def get_custom_callbacks(experiment_name: str, tracking_uri: str, extra_params: dict = None) -> list:
    callbacks = [MLflowLoggerCallback(experiment_name, tracking_uri, extra_params)]
    return callbacks
