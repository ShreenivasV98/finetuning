import argparse
import os
import shutil
from core.export.merger import merge_adapter_and_base
from core.export.gguf_exporter import export_to_gguf

def main():
    parser = argparse.ArgumentParser(description="LLM-Surgery: Export and quantize model to GGUF.")
    parser.add_argument("--adapter_path", type=str, required=True, help="Path to LoRA adapter weights.")
    parser.add_argument("--base_model", type=str, required=True, help="HF model name or path of the base model.")
    parser.add_argument("--output_path", type=str, required=True, help="Path to write the final GGUF file.")
    parser.add_argument("--quantization", type=str, default="q4_k_m", help="llama.cpp quantization type (e.g. q4_k_m, q8_0).")
    parser.add_argument("--llama_cpp_path", type=str, default=None, help="Path to directory containing llama.cpp tools.")
    
    args = parser.parse_args()
    
    # Define a temporary folder for the merged weights
    temp_merged_dir = args.output_path.replace(".gguf", "_temp_merged")
    
    try:
        print("[*] Phase 1: Merging LoRA adapter weights with base model...")
        merge_adapter_and_base(args.base_model, args.adapter_path, temp_merged_dir)
        
        print("[*] Phase 2: Converting merged model to GGUF structure...")
        success = export_to_gguf(
            merged_model_dir=temp_merged_dir,
            output_gguf_path=args.output_path,
            quantization_type=args.quantization,
            llama_cpp_path=args.llama_cpp_path
        )
        
        if success:
            print(f"[*] Export completed successfully! GGUF binary ready at: {args.output_path}")
        else:
            print("[!] Export pipeline completed, but GGUF binaries could not be fully compiled.")
            
    finally:
        # Clean up temporary directories
        if os.path.exists(temp_merged_dir):
            print(f"[*] Cleaning up temporary directory: {temp_merged_dir}")
            shutil.rmtree(temp_merged_dir, ignore_errors=True)

if __name__ == "__main__":
    main()
