import os
import sys
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Set up ffmpeg path early (before importing videollama_runner)
# This ensures the processor can find ffmpeg when it initializes
try:
    import imageio_ffmpeg
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    ffmpeg_dir = os.path.dirname(ffmpeg_exe)
    current_path = os.environ.get("PATH", "")
    if ffmpeg_dir not in current_path:
        os.environ["PATH"] = ffmpeg_dir + os.pathsep + current_path
    os.environ["FFMPEG_BINARY"] = ffmpeg_exe
    os.environ["FFMPEG_PATH"] = ffmpeg_exe
    
    # Create ffmpeg.exe and ffprobe.exe copies so subprocess calls can find them
    # ffmpeg-python uses subprocess.run(['ffmpeg', ...]) which looks for 'ffmpeg' in PATH
    import shutil
    import glob
    
    # Create ffmpeg.exe copy
    ffmpeg_exe_short = os.path.join(ffmpeg_dir, "ffmpeg.exe")
    if not os.path.exists(ffmpeg_exe_short) and os.path.exists(ffmpeg_exe):
        try:
            shutil.copy2(ffmpeg_exe, ffmpeg_exe_short)
        except Exception:
            pass
    
    # Create ffprobe.exe copy (ffmpeg.probe needs ffprobe)
    # First check if ffprobe exists with version suffix
    ffprobe_pattern = os.path.join(ffmpeg_dir, "ffprobe*.exe")
    ffprobe_files = glob.glob(ffprobe_pattern)
    if ffprobe_files:
        # ffprobe exists, create a copy with short name
        ffprobe_original = ffprobe_files[0]
        ffprobe_exe_short = os.path.join(ffmpeg_dir, "ffprobe.exe")
        if not os.path.exists(ffprobe_exe_short):
            try:
                shutil.copy2(ffprobe_original, ffprobe_exe_short)
            except Exception:
                pass
    else:
        # ffprobe doesn't exist - on some systems ffmpeg can act as ffprobe
        # Create ffprobe.exe as a copy of ffmpeg.exe
        ffprobe_exe_short = os.path.join(ffmpeg_dir, "ffprobe.exe")
        if not os.path.exists(ffprobe_exe_short) and os.path.exists(ffmpeg_exe):
            try:
                shutil.copy2(ffmpeg_exe, ffprobe_exe_short)
            except Exception:
                pass
    
    # Patch ffmpeg-python to use our binary directly (before processor loads)
    # This ensures the processor can find ffmpeg when it uses ffmpeg.probe()
    try:
        import ffmpeg
        import subprocess
        import json
        
        # Use the short name if available
        ffmpeg_to_use = ffmpeg_exe_short if os.path.exists(ffmpeg_exe_short) else ffmpeg_exe
        
        # Store original probe
        original_probe = ffmpeg.probe
        
        def patched_probe(filename, **kwargs):
            # ffmpeg.probe actually uses ffprobe, not ffmpeg
            # Check for ffprobe in the same directory
            ffprobe_exe = os.path.join(os.path.dirname(ffmpeg_to_use), "ffprobe.exe")
            if not os.path.exists(ffprobe_exe):
                # Try to find ffprobe with version suffix
                ffprobe_dir = os.path.dirname(ffmpeg_to_use)
                import glob
                ffprobe_files = glob.glob(os.path.join(ffprobe_dir, "ffprobe*.exe"))
                if ffprobe_files:
                    ffprobe_exe = ffprobe_files[0]
                else:
                    # Fallback: create ffprobe from ffmpeg (they might be the same binary)
                    # Or use ffmpeg with different syntax
                    ffprobe_exe = ffmpeg_to_use
            
            # Use ffprobe (or ffmpeg) to probe the file
            result = subprocess.run(
                [ffprobe_exe, '-v', 'error', '-print_format', 'json', '-show_format', '-show_streams', filename],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30
            )
            
            if result.returncode != 0:
                stderr_msg = result.stderr.decode('utf-8', errors='ignore')
                raise Exception(f"FFprobe failed: {stderr_msg}")
            
            return json.loads(result.stdout.decode('utf-8'))
        
        # Replace ffmpeg.probe globally
        ffmpeg.probe = patched_probe
        
    except Exception:
        # If patching fails, continue - might work with PATH
        pass
except Exception:
    pass

# Local import (after setting up PATH)
from videollama_runner import run_video_understanding, RunnerConfig, InferenceResult, InferenceError


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def main() -> None:
    load_dotenv()

    st.set_page_config(page_title="Video Understanding - VideoLLaMA3", layout="wide")
    st.title("Video Understanding with VideoLLaMA3")
    st.caption(
        "Upload a video, enter a question, and run VideoLLaMA3 video understanding locally."
    )
    
    # Check if model is cached (check default model path)
    from videollama_runner import is_model_cached
    default_model_path = "DAMO-NLP-SG/VideoLLaMA3-7B"
    model_cached = is_model_cached(default_model_path)
    
    # Show info about model download if needed
    if not model_cached:
        st.info("⚠️ **Model not cached yet!** Run `download_model.bat` first to download the model (~30GB) and avoid timeouts.")
    
    with st.expander("ℹ️ First time setup - Download model", expanded=not model_cached):
        st.markdown(f"""
        **Model Status:** {'✓ Model is cached and ready' if model_cached else '✗ Model not downloaded yet'}
        
        **Before using this app, download the model first to avoid timeouts:**
        
        1. Run the download script: `download_model.bat` (Windows) or `download_model.ps1` (PowerShell)
        2. Wait for the model to download (~30GB, may take 15-30 minutes)
        3. Once downloaded, the model will be cached and the app will use it automatically
        
        **Or run manually:**
        ```bash
        python download_model.py
        ```
        
        The model will be cached in your HuggingFace cache directory (usually `~/.cache/huggingface/`).
        """)

    # Sidebar configuration
    st.sidebar.header("Configuration")

    model_path = st.sidebar.text_input(
        "Model Path",
        value="DAMO-NLP-SG/VideoLLaMA3-7B",
        help=("HuggingFace model path. Default: DAMO-NLP-SG/VideoLLaMA3-7B"),
    )

    device = st.sidebar.selectbox(
        "Device",
        options=["auto", "cuda", "cuda:0", "cpu"],
        index=0,
        help=(
            "Choose 'auto' to let the system automatically distribute the model across GPU/CPU "
            "(recommended if you have limited GPU memory). "
            "Use 'cpu' for CPU-only mode (slower but works with any system)."
        ),
    )

    max_new_tokens = st.sidebar.slider(
        "Max new tokens",
        min_value=16,
        max_value=2048,
        value=256,
        step=16,
    )
    temperature = st.sidebar.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.2,
        step=0.05,
    )
    
    fps = st.sidebar.slider(
        "Video FPS (sampling rate)",
        min_value=0.1,
        max_value=10.0,
        value=1.0,
        step=0.1,
        help="Frames per second to sample from the video (default: 1.0)",
    )
    
    max_frames = st.sidebar.slider(
        "Max frames",
        min_value=1,
        max_value=500,
        value=180,
        step=1,
        help="Maximum number of frames to process from the video (default: 180)",
    )
    
    if st.sidebar.button("Clear Model Cache", help="Free memory by clearing cached model"):
        from videollama_runner import clear_model_cache
        clear_model_cache()
        st.sidebar.success("Model cache cleared!")

    # Main UI
    st.subheader("1) Upload a video")
    uploaded_video = st.file_uploader(
        "Choose a video file",
        type=[
            "mp4",
            "mov",
            "avi",
            "mkv",
            "webm",
            "m4v",
        ],
        accept_multiple_files=False,
    )

    st.subheader("2) Enter your question")
    question = st.text_input(
        "Question",
        value="Describe the main actions happening in this video.",
        placeholder="e.g., What is the person doing after opening the door?",
    )

    st.subheader("3) Run inference")
    run_button = st.button("Run Video Understanding", type="primary", use_container_width=True)

    output_col, meta_col = st.columns([2, 1])

    if run_button:
        if uploaded_video is None:
            st.error("Please upload a video first.")
            return
        if not question.strip():
            st.error("Please enter a question.")
            return

        # Prepare temp storage
        base_dir = Path(__file__).parent
        uploads_dir = base_dir / "uploads"
        ensure_dir(uploads_dir)

        # Save uploaded file to disk
        # Reset file pointer to beginning
        uploaded_video.seek(0)
        
        video_suffix = Path(uploaded_video.name).suffix
        if not video_suffix:
            video_suffix = ".mp4"  # Default extension
        
        # Create a unique filename to avoid conflicts
        import uuid
        unique_id = uuid.uuid4().hex[:8]
        video_filename = f"video_{unique_id}{video_suffix}"
        tmp_path = uploads_dir / video_filename
        
        # Write the file
        with open(tmp_path, "wb") as f:
            f.write(uploaded_video.read())
        
        # Verify file was written
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            st.error(f"Failed to save uploaded video file.")
            return
        
        # Convert to absolute path string
        tmp_path_str = str(tmp_path.absolute())

        with st.spinner("Running VideoLLaMA3 inference... this may take a while on first run (model will be downloaded if not cached)"):
            cfg = RunnerConfig(
                model_path=model_path,
                device=device,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                fps=fps,
                max_frames=max_frames,
            )
            try:
                result: InferenceResult = run_video_understanding(
                    video_path=tmp_path_str,
                    question=question,
                    config=cfg,
                )
            except InferenceError as e:
                st.error(e.user_message)
                with st.expander("Technical details", expanded=False):
                    st.code(e.debug_message)
                return
            except Exception as e:  # unexpected error surface
                st.error("Unexpected error during inference.")
                with st.expander("Technical details", expanded=False):
                    st.code(str(e))
                return

        with output_col:
            st.markdown("**Answer:**")
            st.write(result.text or "(Empty response)")

        with meta_col:
            st.markdown("**Metadata**")
            st.json(result.metadata or {})

        st.success("Done.")


if __name__ == "__main__":
    main()


