"""
Script to pre-download the VideoLLaMA3 model and processor.
Run this script separately before using the Streamlit app to avoid timeouts.
"""

import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoProcessor


def download_model(
    model_path: str = "DAMO-NLP-SG/VideoLLaMA3-7B",
    cache_dir: str = None,
    device: str = "cpu",
    torch_dtype: str = "bfloat16",
):
    """Download and cache the model and processor.
    
    Args:
        model_path: HuggingFace model path
        cache_dir: Optional cache directory (defaults to HuggingFace cache)
        device: Device to load model on ("cpu" recommended for download)
        torch_dtype: Torch dtype for model weights
    """
    print(f"Downloading model: {model_path}")
    print(f"Cache directory: {cache_dir or 'Default HuggingFace cache (~/.cache/huggingface/)'}")
    print(f"Device: {device}")
    print("This may take a while and require ~30GB of disk space...\n")
    
    # Set cache dir if provided
    os.environ["TRANSFORMERS_CACHE"] = cache_dir if cache_dir else os.getenv("TRANSFORMERS_CACHE", "")
    
    # Convert dtype string to torch dtype
    if torch_dtype == "bfloat16":
        dtype = torch.bfloat16
    elif torch_dtype == "float16":
        dtype = torch.float16
    else:
        dtype = torch.float32
    
    try:
        # Download processor first (smaller, faster)
        print("Step 1/2: Downloading processor...")
        processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
            cache_dir=cache_dir,
        )
        print("✓ Processor downloaded successfully\n")
        
        # Download model (large, slow)
        print("Step 2/2: Downloading model (this will take a while)...")
        print("   - Model size: ~30GB")
        print("   - Progress will be shown below...\n")
        
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            device_map=device,
            torch_dtype=dtype,
            cache_dir=cache_dir,
            low_cpu_mem_usage=True,
        )
        
        print("\n✓ Model downloaded successfully!")
        print(f"\nModel is now cached and ready to use.")
        print(f"The Streamlit app will automatically use this cached model.")
        
        return model, processor
        
    except Exception as e:
        print(f"\n✗ Error downloading model: {e}")
        print("\nTroubleshooting tips:")
        print("1. Check your internet connection")
        print("2. Ensure you have enough disk space (~30GB)")
        print("3. If using CPU, ensure you have enough RAM")
        print("4. Try again later if HuggingFace servers are busy")
        raise


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Pre-download VideoLLaMA3 model")
    parser.add_argument(
        "--model-path",
        type=str,
        default="DAMO-NLP-SG/VideoLLaMA3-7B",
        help="HuggingFace model path (default: DAMO-NLP-SG/VideoLLaMA3-7B)",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Cache directory (default: HuggingFace cache)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda", "cuda:0"],
        help="Device to use for downloading (default: cpu)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Torch dtype (default: bfloat16)",
    )
    
    args = parser.parse_args()
    
    try:
        download_model(
            model_path=args.model_path,
            cache_dir=args.cache_dir,
            device=args.device,
            torch_dtype=args.dtype,
        )
    except KeyboardInterrupt:
        print("\n\nDownload interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nFailed to download model: {e}")
        sys.exit(1)

