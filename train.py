import argparse
import sys
from core.training.trainer import train_model

def main():
    parser = argparse.ArgumentParser(description="LLM-Surgery: Parameter-Efficient Fine-Tuning CLI")
    parser.add_argument(
        "--config", 
        type=str, 
        required=True, 
        help="Path to YAML training configuration file."
    )
    parser.add_argument(
        "--experiment_name", 
        type=str, 
        default=None, 
        help="Name of the experiment run. Defaults to setting in config."
    )
    
    args = parser.parse_args()
    
    try:
        print("[*] Starting LLM-Surgery Fine-Tuning Pipeline...")
        train_model(config_path=args.config, experiment_name=args.experiment_name)
    except Exception as e:
        print(f"[!] Critical failure during training: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
