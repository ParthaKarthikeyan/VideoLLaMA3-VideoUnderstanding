from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from huggingface_hub import try_to_load_from_cache


@dataclass
class RunnerConfig:
    model_path: str = "DAMO-NLP-SG/VideoLLaMA3-7B"
    device: str = "auto"  # "auto" | "cuda" | "cpu"
    max_new_tokens: int = 256
    temperature: float = 0.2
    fps: float = 1.0
    max_frames: int = 180
    torch_dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"  # Default to sdpa (works without flash-attn); options: "flash_attention_2", "sdpa", "eager"


@dataclass
class InferenceResult:
    text: str
    metadata: Dict[str, Any]


class InferenceError(RuntimeError):
    def __init__(self, user_message: str, debug_message: str = "") -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.debug_message = debug_message or user_message


# Global model and processor cache to avoid reloading on every inference
_model_cache: Optional[Any] = None
_processor_cache: Optional[Any] = None
_cached_config: Optional[RunnerConfig] = None


def _get_device(device_str: str) -> str:
    """Resolve device string to actual device."""
    if device_str == "auto":
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    return device_str


def _get_torch_dtype(dtype_str: str):
    """Convert dtype string to torch dtype."""
    if dtype_str == "bfloat16":
        return torch.bfloat16
    elif dtype_str == "float16":
        return torch.float16
    elif dtype_str == "float32":
        return torch.float32
    return torch.bfloat16


def _load_model_and_processor(config: RunnerConfig) -> Tuple[Any, Any]:
    """Load model and processor, caching them if config hasn't changed."""
    global _model_cache, _processor_cache, _cached_config
    
    # Check if we can reuse cached model
    if (
        _model_cache is not None
        and _processor_cache is not None
        and _cached_config is not None
        and _cached_config.model_path == config.model_path
        and _cached_config.device == config.device
    ):
        return _model_cache, _processor_cache
    
    try:
        # Determine device and memory strategy
        if config.device == "cpu":
            device_map = "cpu"
            torch_dtype = torch.float32  # Use float32 on CPU for better compatibility
        else:
            # Check if CUDA is available
            if not torch.cuda.is_available():
                device_map = "cpu"
                torch_dtype = torch.float32
            else:
                # Use auto device_map to let transformers handle memory distribution
                # This will automatically use CPU offloading if GPU memory is insufficient
                device_map = "auto"
                torch_dtype = _get_torch_dtype(config.torch_dtype)
                
                # If specific GPU requested, try to use it but allow fallback
                if config.device.startswith("cuda"):
                    device_idx = config.device.replace("cuda", "").replace(":", "")
                    if device_idx:
                        try:
                            # Try to use specific GPU, but allow CPU offloading if needed
                            device_map = {"": f"cuda:{device_idx}"}
                        except:
                            device_map = "auto"
                    else:
                        device_map = {"": "cuda:0"}
        
        # Try to use flash_attention_2, fallback to default if not available
        attn_impl = config.attn_implementation
        
        # Check if flash-attn is available before trying to use it
        if attn_impl == "flash_attention_2":
            try:
                import flash_attn  # type: ignore
                # Flash-attn is available, we can use it
            except ImportError:
                # Flash-attn not installed, use fallback
                attn_impl = "sdpa" if hasattr(torch.nn.functional, "scaled_dot_product_attention") else "eager"
        
        # Set timeout and ensure we use cached model if available
        model_kwargs = {
            "trust_remote_code": True,
            "device_map": device_map,
            "torch_dtype": torch_dtype,
            "attn_implementation": attn_impl,
            "low_cpu_mem_usage": True,
            "local_files_only": False,  # Allow using cache, but download if needed
        }
        
        try:
            model = AutoModelForCausalLM.from_pretrained(
                config.model_path,
                **model_kwargs
            )
        except Exception as e:
            error_str = str(e).lower()
            # Check for flash-attn related errors and fallback
            if "flash" in error_str or ("attention" in error_str and "flash" in error_str) or "flash_attn" in error_str:
                # Fallback to default attention if flash-attn not available
                model_kwargs["attn_implementation"] = "sdpa" if hasattr(torch.nn.functional, "scaled_dot_product_attention") else "eager"
                try:
                    model = AutoModelForCausalLM.from_pretrained(
                        config.model_path,
                        **model_kwargs
                    )
                except Exception as e2:
                    # If SDPA also fails, try eager (slowest but most compatible)
                    model_kwargs["attn_implementation"] = "eager"
                    model = AutoModelForCausalLM.from_pretrained(
                        config.model_path,
                        **model_kwargs
                    )
            elif "offload" in error_str or "disk" in error_str:
                # If explicit device_map causes offload issues, use auto to allow CPU/disk offloading
                if device_map != "auto" and device_map != "cpu":
                    try:
                        model_kwargs["device_map"] = "auto"
                        model = AutoModelForCausalLM.from_pretrained(
                            config.model_path,
                            **model_kwargs
                        )
                    except Exception as e2:
                        # Final fallback: CPU only
                        model_kwargs["device_map"] = "cpu"
                        model_kwargs["torch_dtype"] = torch.float32
                        model = AutoModelForCausalLM.from_pretrained(
                            config.model_path,
                            **model_kwargs
                        )
                else:
                    raise
            else:
                raise
        processor = AutoProcessor.from_pretrained(
            config.model_path,
            trust_remote_code=True,
            local_files_only=False,  # Use cache if available
        )
        
        # Cache for reuse
        _model_cache = model
        _processor_cache = processor
        _cached_config = config
        
        return model, processor
    except Exception as e:
        raise InferenceError(
            user_message="Failed to load VideoLLaMA3 model. Check your internet connection and model path.",
            debug_message=f"Error loading model from {config.model_path}: {str(e)}\n\n"
            f"Make sure transformers>=4.46.3 is installed and you have enough VRAM (15+ GB recommended).",
        )


def run_video_understanding(video_path: str, question: str, config: RunnerConfig) -> InferenceResult:
    """Run VideoLLaMA3 video understanding on a given video and question.
    
    This implements the pattern from the 04_video_understanding.ipynb notebook.
    """
    # Normalize the video path - ensure it's an absolute path
    video_path = os.path.abspath(os.path.normpath(video_path))
    
    if not os.path.isfile(video_path):
        raise InferenceError(
            user_message="Video file not found.",
            debug_message=f"Missing file: {video_path}\nCurrent working directory: {os.getcwd()}",
        )
    
    if not question.strip():
        raise InferenceError("Question cannot be empty.")
    
    try:
        # Ensure ffmpeg is available (needed for video processing)
        # Try to use imageio-ffmpeg's bundled ffmpeg if available
        try:
            import imageio_ffmpeg
            import shutil
            
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            ffmpeg_dir = os.path.dirname(ffmpeg_exe)
            
            # Add to PATH (must be done before importing decord/ffmpeg)
            current_path = os.environ.get("PATH", "")
            if ffmpeg_dir not in current_path:
                os.environ["PATH"] = ffmpeg_dir + os.pathsep + current_path
            
            # Set FFMPEG_BINARY for ffmpeg-python library
            os.environ["FFMPEG_BINARY"] = ffmpeg_exe
            os.environ["FFMPEG_PATH"] = ffmpeg_exe
            
            # Configure ffmpeg-python to use our binary
            # ffmpeg-python uses subprocess.run(['ffmpeg', ...]), so it needs ffmpeg in PATH
            # We've already added it to PATH, but let's also try to patch ffmpeg-python if needed
            try:
                import ffmpeg
                # Test if ffmpeg can be found
                import shutil
                ffmpeg_in_path = shutil.which('ffmpeg')
                if not ffmpeg_in_path:
                    # If still not found, the PATH change might not have propagated
                    # Try to manually patch the subprocess call (advanced - may not work)
                    pass
            except ImportError:
                pass
            
            # For decord, we need to set it before importing
            # But since processor might already be loaded, try to configure decord if possible
            try:
                # Check if we can configure decord runtime
                import decord
                # Try to set the ffmpeg path for decord
                # Decord checks for ffmpeg at runtime, so setting PATH should help
                # But we can also try to patch decord's ffmpeg path if needed
                if hasattr(decord, 'set_ffmpeg_path'):
                    decord.set_ffmpeg_path(ffmpeg_exe)
            except ImportError:
                pass
            except Exception:
                # Decord might already be initialized, continue anyway
                pass
            
            # Create ffmpeg.exe (without version suffix) so subprocess can find it
            # ffmpeg-python uses subprocess.run(['ffmpeg', ...]) which looks for 'ffmpeg' in PATH
            ffmpeg_exe_short = os.path.join(ffmpeg_dir, "ffmpeg.exe")
            if not os.path.exists(ffmpeg_exe_short) and os.path.exists(ffmpeg_exe):
                try:
                    # Create a copy with the standard name
                    shutil.copy2(ffmpeg_exe, ffmpeg_exe_short)
                except Exception as copy_err:
                    # If copy fails, try creating a hard link (works on Windows)
                    try:
                        if hasattr(os, 'link'):
                            os.link(ffmpeg_exe, ffmpeg_exe_short)
                        elif hasattr(os, 'symlink'):
                            # Symlink (requires admin on older Windows)
                            os.symlink(ffmpeg_exe, ffmpeg_exe_short, target_is_directory=False)
                    except Exception:
                        # If all fails, we'll rely on PATH with the full executable name
                        # But this might not work for subprocess calls looking for 'ffmpeg'
                        pass
                
        except Exception as e:
            # imageio-ffmpeg not available or can't get ffmpeg path
            # Continue anyway - might work with system ffmpeg
            pass
        
        # Load model and processor (cached)
        model, processor = _load_model_and_processor(config)
        
        # Create conversation in the format expected by VideoLLaMA3
        # This matches the notebook pattern exactly
        # Use forward slashes for video_path (works on both Windows and Unix)
        video_path_normalized = video_path.replace("\\", "/")
        
        conversation = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": {
                            "video_path": video_path_normalized,
                            "fps": config.fps,
                            "max_frames": config.max_frames,
                        },
                    },
                    {
                        "type": "text",
                        "text": question,
                    },
                ],
            }
        ]
        
        # Process conversation (matching notebook)
        # Wrap in try-except to catch file-related errors
        try:
            # Patch ffmpeg-python to use our ffmpeg binary directly
            # ffmpeg-python uses subprocess which might not find ffmpeg in PATH on Windows
            try:
                import ffmpeg
                import imageio_ffmpeg
                import subprocess
                
                # Get the ffmpeg executable path
                ffmpeg_exe_full = imageio_ffmpeg.get_ffmpeg_exe()
                ffmpeg_dir = os.path.dirname(ffmpeg_exe_full)
                ffmpeg_exe_short = os.path.join(ffmpeg_dir, "ffmpeg.exe")
                
                # Ensure the short name exists
                if not os.path.exists(ffmpeg_exe_short) and os.path.exists(ffmpeg_exe_full):
                    import shutil
                    try:
                        shutil.copy2(ffmpeg_exe_full, ffmpeg_exe_short)
                    except Exception:
                        pass
                
                # Use the short name if available, otherwise use full name
                ffmpeg_to_use = ffmpeg_exe_short if os.path.exists(ffmpeg_exe_short) else ffmpeg_exe_full
                
                # Monkey-patch ffmpeg to use our binary path
                # ffmpeg-python internally uses subprocess.run(['ffmpeg', ...])
                # We need to patch where it constructs the command
                
                # Patch the _run function if it exists
                if hasattr(ffmpeg, '_run'):
                    original_run = ffmpeg._run
                    
                    def patched_run(stream, cmd=None, **kwargs):
                        # Get the command
                        if cmd is None:
                            if hasattr(ffmpeg, 'get_args'):
                                cmd = ffmpeg.get_args(stream)
                            elif hasattr(stream, 'compile'):
                                cmd = stream.compile()
                            else:
                                # Fallback - try to get args from stream
                                cmd = stream.get_args()
                        
                        # Replace 'ffmpeg' with full path
                        if isinstance(cmd, list) and len(cmd) > 0 and cmd[0] == 'ffmpeg':
                            cmd[0] = ffmpeg_to_use
                        elif isinstance(cmd, list) and len(cmd) > 0 and 'ffmpeg' in str(cmd[0]):
                            cmd[0] = ffmpeg_to_use
                        
                        # Call original with modified command
                        return original_run(stream, cmd=cmd, **kwargs)
                    
                    ffmpeg._run = patched_run
                
                # Patch probe function directly - this is what the processor uses
                original_probe = ffmpeg.probe
                
                def patched_probe(filename, **kwargs):
                    # Use subprocess directly with our ffmpeg binary
                    import subprocess
                    import json
                    
                    # Run ffmpeg probe with our binary
                    result = subprocess.run(
                        [ffmpeg_to_use, '-v', 'error', '-print_format', 'json', '-show_format', '-show_streams', filename],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        timeout=30
                    )
                    
                    if result.returncode != 0:
                        stderr_msg = result.stderr.decode('utf-8', errors='ignore')
                        raise Exception(f"FFmpeg probe failed: {stderr_msg}")
                    
                    return json.loads(result.stdout.decode('utf-8'))
                
                # Replace ffmpeg.probe with our patched version
                ffmpeg.probe = patched_probe
                    
            except Exception as patch_err:
                # If patching fails, try to ensure PATH is correct and continue
                # The processor might still work if PATH is set correctly
                pass
            
            inputs = processor(conversation=conversation, return_tensors="pt")
        except Exception as e:
            error_msg = str(e)
            error_type = type(e).__name__
            
            # Check if it's a file not found error
            if "cannot find" in error_msg.lower() or "winerror 2" in error_msg.lower() or "file not found" in error_msg.lower():
                # Additional diagnostics
                file_info = ""
                if os.path.exists(video_path):
                    try:
                        file_info = f"File exists: Yes\nFile size: {os.path.getsize(video_path)} bytes\nFile readable: {os.access(video_path, os.R_OK)}"
                    except Exception:
                        file_info = "File exists but cannot read details"
                else:
                    file_info = "File does not exist at the specified path"
                
                # Check ffmpeg availability for diagnostics
                ffmpeg_info = ""
                try:
                    import imageio_ffmpeg
                    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
                    ffmpeg_info = f"FFmpeg found: {ffmpeg_exe}\nFFmpeg executable exists: {os.path.exists(ffmpeg_exe)}"
                except Exception as e:
                    ffmpeg_info = f"FFmpeg check failed: {str(e)}"
                
                raise InferenceError(
                    user_message="Video file could not be processed. The file may be corrupted, in an unsupported format, or missing required dependencies (ffmpeg).",
                    debug_message=f"Error processing video file:\n"
                    f"Path: {video_path_normalized}\n"
                    f"Error type: {error_type}\n"
                    f"Error message: {error_msg}\n"
                    f"{file_info}\n\n"
                    f"{ffmpeg_info}\n\n"
                    f"Possible solutions:\n"
                    f"1. Ensure the video file is in a supported format (MP4, AVI, MOV, etc.)\n"
                    f"2. The app should automatically use bundled ffmpeg from imageio-ffmpeg\n"
                    f"3. Try re-encoding the video file to a standard MP4 format\n"
                    f"4. Restart the Streamlit app to reload environment variables",
                )
            
            # If it's another type of error, re-raise with context
            raise InferenceError(
                user_message="An error occurred while processing the video.",
                debug_message=f"Error type: {error_type}\nError message: {error_msg}\nVideo path: {video_path_normalized}",
            ) from e
        
        # Move inputs to appropriate device
        device = _get_device(config.device)
        inputs = {k: v.cuda() if isinstance(v, torch.Tensor) and device.startswith("cuda") else v for k, v in inputs.items()}
        
        # Convert pixel_values to bfloat16 if present
        if "pixel_values" in inputs and isinstance(inputs["pixel_values"], torch.Tensor):
            inputs["pixel_values"] = inputs["pixel_values"].to(_get_torch_dtype(config.torch_dtype))
        
        # Generate response (matching notebook)
        generate_kwargs = {
            **inputs,
            "max_new_tokens": config.max_new_tokens,
        }
        if config.temperature > 0:
            generate_kwargs["temperature"] = config.temperature
        
        with torch.inference_mode():
            output_ids = model.generate(**generate_kwargs)
        
        # Decode response (matching notebook)
        response = processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        
        # Extract just the answer part (model might include the conversation)
        # Try to extract only the generated part
        if question in response:
            # Sometimes the response includes the full conversation, try to extract just the answer
            parts = response.split(question)
            if len(parts) > 1:
                response = parts[-1].strip()
        
        return InferenceResult(
            text=response,
            metadata={
                "device": device,
                "max_new_tokens": config.max_new_tokens,
                "temperature": config.temperature,
                "fps": config.fps,
                "max_frames": config.max_frames,
            },
        )
        
    except InferenceError:
        raise
    except Exception as e:
        raise InferenceError(
            user_message="An error occurred during video understanding inference.",
            debug_message=f"Error: {str(e)}\n\n"
            f"Make sure:\n"
            f"- Video file is a valid video format\n"
            f"- Model is properly loaded\n"
            f"- You have enough GPU/CPU memory\n"
            f"- transformers and torch are correctly installed",
        )


def is_model_cached(model_path: str) -> bool:
    """Check if the model is already downloaded and cached.
    
    Args:
        model_path: HuggingFace model path
        
    Returns:
        True if model is cached, False otherwise
    """
    try:
        # Try to load the config with local_files_only=True
        # If this succeeds, the model files are cached
        from transformers import AutoConfig
        
        config = AutoConfig.from_pretrained(
            model_path, 
            local_files_only=True,
            trust_remote_code=True
        )
        
        # Config loaded successfully, model is cached
        # (even if some shards might be missing, the presence of config
        # indicates the model download process completed)
        return True
        
    except (OSError, FileNotFoundError, Exception) as e:
        # Model not in cache or error loading
        # Check if it's a "file not found" type error or something else
        error_msg = str(e).lower()
        if "no such file" in error_msg or "not found" in error_msg or "local_files_only" in error_msg:
            return False
        # For other errors, return False to be safe
        return False


def clear_model_cache() -> None:
    """Clear the cached model and processor to free memory."""
    global _model_cache, _processor_cache, _cached_config
    _model_cache = None
    _processor_cache = None
    _cached_config = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
