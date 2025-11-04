# Quick Start: VideoLLaMA3 on RunPod

## Quick Setup (5 minutes)

### 1. Create RunPod Pod

1. Go to https://www.runpod.io/console/pods
2. Click **"New Pod"**
3. Select:
   - **GPU**: RTX 3090 or better (24GB+ VRAM recommended)
   - **Template**: **Jupyter Notebook** (easiest option)
   - **Volume**: Create 100GB+ volume for model storage
4. Click **"Deploy"**

### 2. Access Jupyter

Once pod is running:

1. In RunPod console, click **"Connect"** on your pod
2. Click **"TCP Port Mappings"**
3. Map port **8888** to a public port
4. Click **"Jupyter"** button - it will open Jupyter in a new tab

### 3. Upload Notebook

1. In Jupyter, navigate to your workspace folder
2. Click **"Upload"** button
3. Upload `04_video_understanding.ipynb`
4. Upload your video files (or create a `visuals/` folder)

### 4. Run Notebook

1. Open `04_video_understanding.ipynb`
2. Run all cells - the notebook will automatically:
   - Detect CUDA/GPU
   - Use GPU settings (max_frames=180, bfloat16)
   - Download model if needed
3. Enjoy fast GPU inference! 🚀

## Alternative: SSH Setup (More Control)

If you prefer more control or want to use the setup script:

### 1. Get SSH Credentials

1. In RunPod console, click **"Connect"** on your pod
2. Copy the **SSH command** (looks like: `ssh root@abc123.runpod.net -p 12345`)

### 2. Connect via SSH

```bash
# On Windows (PowerShell or WSL)
ssh root@<your-pod-id>.runpod.net -p <port>

# On Mac/Linux
ssh root@<your-pod-id>.runpod.net -p <port>
```

### 3. Run Setup Script

```bash
# Upload setup script first (or copy-paste it)
wget https://raw.githubusercontent.com/your-repo/runpod_setup.sh
chmod +x runpod_setup.sh
./runpod_setup.sh
```

Or manually install:

```bash
apt-get update
apt-get install -y ffmpeg git
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers accelerate pillow matplotlib opencv-python decord ffmpeg-python imageio-ffmpeg
pip install jupyter
```

### 4. Start Jupyter

```bash
jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root
```

### 5. Access Jupyter

1. In RunPod console, create TCP port mapping for port 8888
2. Access: `http://<pod-id>.runpod.net:<mapped-port>`

## Cost Tips

- **Stop pods when not in use** - billed per second
- Use **spot instances** for 60-80% savings
- Pre-download models to avoid repeated downloads
- Use smaller GPUs for testing, larger for production

## Troubleshooting

### "CUDA not available"
- Make sure you selected a GPU instance
- Check: `nvidia-smi` in terminal
- Restart pod if needed

### "Out of memory"
- Use smaller GPU (but slower)
- Reduce `max_frames` in notebook
- Use model quantization

### "Model download slow"
- Use RunPod's network volume (faster downloads)
- Pre-download models before starting

### "Can't connect to Jupyter"
- Check TCP port mapping in RunPod console
- Verify port 8888 is mapped
- Check pod status (must be running)

## Next Steps

1. Upload your videos to the pod
2. Run the notebook
3. Download results back to your local machine
4. Stop the pod when done (save money!)

## Example Workflow

```python
# The notebook will automatically detect GPU and use optimal settings:
# - device = "cuda" (auto-detected)
# - max_frames = 180 (GPU default)
# - torch_dtype = bfloat16 (GPU default)
# - Fast inference on GPU! 🚀
```

