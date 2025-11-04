#!/bin/bash
# RunPod Setup Script for VideoLLaMA3
# Run this on your RunPod instance after SSH connection

echo "🚀 Setting up RunPod for VideoLLaMA3..."

# Update system
echo "📦 Updating system packages..."
apt-get update -y

# Install system dependencies
echo "📦 Installing system dependencies (ffmpeg, git, wget)..."
apt-get install -y ffmpeg git wget curl

# Install PyTorch with CUDA support
echo "📦 Installing PyTorch with CUDA 11.8..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install transformers and other ML libraries
echo "📦 Installing ML libraries..."
pip install transformers accelerate
pip install huggingface-hub

# Install video processing libraries
echo "📦 Installing video processing libraries..."
pip install pillow matplotlib opencv-python decord ffmpeg-python imageio-ffmpeg

# Install Jupyter
echo "📦 Installing Jupyter..."
pip install jupyter ipywidgets jupyterlab

# Setup Jupyter
echo "🔧 Setting up Jupyter..."
jupyter notebook --generate-config

# Create a simple password (change this!)
JUPYTER_PASSWORD="videollama3"
echo "c.NotebookApp.password = '$(python3 -c "from jupyter_server.auth import passwd; print(passwd(\"$JUPYTER_PASSWORD\"))")'" >> ~/.jupyter/jupyter_notebook_config.py

# Start Jupyter
echo "🚀 Starting Jupyter Notebook..."
nohup jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root > jupyter.log 2>&1 &

echo "✅ Setup complete!"
echo ""
echo "📝 Next steps:"
echo "1. Check RunPod console for TCP port mapping (port 8888)"
echo "2. Access Jupyter at: http://<your-pod-id>.runpod.net:<mapped-port>"
echo "3. Password: videollama3 (change this in production!)"
echo ""
echo "📋 To check Jupyter status:"
echo "   tail -f jupyter.log"
echo ""
echo "📋 To stop Jupyter:"
echo "   pkill -f jupyter"

