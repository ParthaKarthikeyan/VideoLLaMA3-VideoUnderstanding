"""
Helper script to upload files to RunPod via SSH
Usage: python runpod_upload.py <pod-ssh-url> <local-file> <remote-path>
"""
import subprocess
import sys
import os

def upload_file(ssh_url, local_file, remote_path):
    """Upload a file to RunPod via SCP"""
    if not os.path.exists(local_file):
        print(f"❌ Error: Local file '{local_file}' not found")
        return False
    
    # Extract host and port from SSH URL
    # Format: ssh root@<pod-id>.runpod.net -p <port>
    if ' -p ' in ssh_url:
        parts = ssh_url.split(' -p ')
        host = parts[0].replace('ssh root@', '').replace('ssh ', '').replace('root@', '')
        port = parts[1].split()[0] if len(parts) > 1 else '22'
    else:
        host = ssh_url.replace('ssh root@', '').replace('ssh ', '').replace('root@', '')
        port = '22'
    
    # Build SCP command
    scp_cmd = f"scp -P {port} {local_file} root@{host}:{remote_path}"
    
    print(f"📤 Uploading {local_file} to {host}:{remote_path}...")
    print(f"   Command: {scp_cmd}")
    
    try:
        result = subprocess.run(scp_cmd, shell=True, check=True)
        print(f"✅ Upload successful!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Upload failed: {e}")
        return False

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python runpod_upload.py <ssh-url> <local-file> <remote-path>")
        print("\nExample:")
        print("  python runpod_upload.py 'ssh root@abc123.runpod.net -p 12345' notebook.ipynb /workspace/")
        print("\nOr use scp directly:")
        print("  scp -P <port> notebook.ipynb root@<pod-id>.runpod.net:/workspace/")
        sys.exit(1)
    
    ssh_url = sys.argv[1]
    local_file = sys.argv[2]
    remote_path = sys.argv[3]
    
    upload_file(ssh_url, local_file, remote_path)

