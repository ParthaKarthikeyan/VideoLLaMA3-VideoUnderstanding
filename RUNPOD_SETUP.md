# RunPod Setup Guide for VideoLLaMA3

This guide will help you set up VideoLLaMA3 to run on RunPod GPU instances.

## Prerequisites

1. RunPod account (https://www.runpod.io)
2. RunPod API key (from your account settings)
3. SSH client (Windows: PuTTY or WSL, Mac/Linux: built-in)

## Step 1: Create a RunPod Pod

1. Go to https://www.runpod.io/console/pods
2. Click "New Pod"
3. Select GPU:
   - **Recommended**: RTX 3090, RTX 4090, or A100 (24GB+ VRAM)
   - Minimum: RTX 3060 (12GB VRAM) - may need to reduce max_frames
4. Select template:
   - **PyTorch 2.0** or **Jupyter Notebook** template
   - Or use **Custom** and we'll install everything
5. Configure:
   - **Container Image**: `runpod/pytorch:2.0.1-py3.10-cuda11.8.0-devel`
   - **Volume**: Create a new volume (100GB+) for model storage
   - **Network Volume**: Optional but recommended for faster model downloads
6. Click "Continue" and then "Deploy"

## Step 2: Connect to Your Pod

Once your pod is running:

1. Get the connection info:
   - **SSH Command**: Copy from RunPod console
   - Format: `ssh root@<pod-id>-<xxxxx>.runpod.net -p <port>`
   
2. Connect via SSH:
   ```bash
   ssh root@<your-pod-id>.runpod.net -p <port>
   ```

## Step 3: Install Dependencies

Once connected to your RunPod pod, run:

```bash
# Update system
apt-get update

# Install system dependencies
apt-get install -y ffmpeg git wget

# Install Python packages
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers accelerate
pip install pillow matplotlib opencv-python decord ffmpeg-python imageio-ffmpeg
pip install jupyter ipywidgets

# Install HuggingFace Hub for model downloads
pip install huggingface-hub
```

## Step 4: Setup Jupyter Notebook

```bash
# Generate Jupyter config
jupyter notebook --generate-config

# Set password (optional but recommended)
jupyter notebook password

# Start Jupyter (will run in background)
nohup jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root > jupyter.log 2>&1 &

# Get the access token
cat ~/.jupyter/jupyter_notebook_config.json | grep password
# Or check the log
tail -20 jupyter.log
```

## Step 5: Access Jupyter from Your Local Machine

1. In RunPod console, create a **Public TCP Tunnel**:
   - Go to your pod's "Connect" tab
   - Click "TCP Port Mappings"
   - Map port 8888 (Jupyter) to a public port

2. Access Jupyter:
   - URL: `http://<pod-id>.runpod.net:<public-port>`
   - Enter the password you set

## Step 6: Upload Your Notebook

1. In Jupyter, create a new folder or navigate to your volume
2. Upload `04_video_understanding.ipynb` from your local machine
3. Upload your video files to the pod (via Jupyter or SCP)

## Step 7: Configure Notebook for RunPod

The notebook will automatically detect CUDA on RunPod and use GPU settings.

## Alternative: Use RunPod's Jupyter Template

If you used the Jupyter Notebook template:
1. Access Jupyter directly from RunPod console
2. No SSH setup needed
3. Upload notebook and run directly

## Troubleshooting

### Out of Memory
- Reduce `max_frames` in the notebook
- Use quantization (8-bit or 4-bit)
- Choose a larger GPU instance

### Model Download Issues
- Use RunPod's network volume for faster downloads
- Pre-download models to the volume before starting

### Connection Issues
- Check RunPod console for pod status
- Verify SSH credentials
- Check firewall settings

## Cost Optimization

- **Stop pods when not in use** (billed per second)
- Use **spot instances** for lower costs
- **Pre-download models** to avoid repeated downloads

## Next Steps

1. Upload your notebook to RunPod
2. Update video paths if needed
3. Run the notebook cells
4. Download results back to your local machine

