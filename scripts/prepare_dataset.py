import os
import argparse
from core.data.loader import load_raw_dataset
from core.data.splitter import split_dataset

def main():
    parser = argparse.ArgumentParser(description="LLM-Surgery: Prepare and split dataset.")
    parser.add_argument("--input", type=str, required=True, help="Path to raw JSONL/CSV file.")
    parser.add_argument("--task", type=str, required=True, help="Task type (e.g. instruction, classification, summarisation).")
    parser.add_argument("--output", type=str, required=True, help="Directory to save the processed splits.")
    parser.add_argument("--val_split", type=float, default=0.1, help="Validation split ratio (0.0 to 1.0).")
    parser.add_argument("--test_split", type=float, default=0.1, help="Test split ratio (0.0 to 1.0).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting.")
    
    args = parser.parse_args()
    
    print(f"[*] Loading raw dataset from: {args.input}")
    dataset = load_raw_dataset(args.input)
    print(f"[*] Successfully loaded {len(dataset)} samples.")
    
    print(f"[*] Splitting dataset (val={args.val_split}, test={args.test_split})")
    split_dict = split_dataset(dataset, val_split=args.val_split, test_split=args.test_split, seed=args.seed)
    
    os.makedirs(args.output, exist_ok=True)
    
    for split_name, split_dataset_obj in split_dict.items():
        output_file = os.path.join(args.output, f"{split_name}.jsonl")
        print(f"[*] Saving {split_name} split ({len(split_dataset_obj)} samples) to: {output_file}")
        split_dataset_obj.to_json(output_file)
        
    print("[*] Data preparation completed successfully!")

if __name__ == "__main__":
    main()
