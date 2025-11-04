"""
RunPod Helper Script
Provides utilities for working with RunPod instances
"""
import requests
import json
import time
from typing import Optional, Dict, Any

class RunPodHelper:
    """Helper class for RunPod operations"""
    
    def __init__(self, api_key: str):
        """
        Initialize RunPod helper
        
        Args:
            api_key: Your RunPod API key from account settings
        """
        self.api_key = api_key
        self.base_url = "https://api.runpod.io/graphql"
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
    
    def list_pods(self) -> Dict[str, Any]:
        """List all your RunPod pods"""
        query = """
        query {
            myself {
                pods {
                    id
                    name
                    desiredStatus
                    lastStatusChange
                    runtime {
                        uptimeInSeconds
                        ports {
                            ip
                            isIpPublic
                            privatePort
                            publicPort
                            type
                        }
                        gpu {
                            id
                            gpuUtilPercent
                            memoryUtilPercent
                        }
                    }
                    machine {
                        podHostId
                        imageName
                        machineId
                        machineTypeId
                    }
                }
            }
        }
        """
        
        response = requests.post(
            self.base_url,
            json={"query": query},
            headers=self.headers
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            raise Exception(f"Failed to list pods: {response.text}")
    
    def get_pod_info(self, pod_id: str) -> Dict[str, Any]:
        """Get information about a specific pod"""
        pods = self.list_pods()
        
        for pod in pods.get('data', {}).get('myself', {}).get('pods', []):
            if pod['id'] == pod_id:
                return pod
        
        return None
    
    def get_jupyter_port(self, pod_id: str) -> Optional[int]:
        """Get the public port for Jupyter (port 8888)"""
        pod_info = self.get_pod_info(pod_id)
        
        if not pod_info:
            return None
        
        ports = pod_info.get('runtime', {}).get('ports', [])
        for port in ports:
            if port.get('privatePort') == 8888 and port.get('type') == 'TCP':
                return port.get('publicPort')
        
        return None
    
    def get_ssh_command(self, pod_id: str) -> Optional[str]:
        """Get SSH command for connecting to pod"""
        pod_info = self.get_pod_info(pod_id)
        
        if not pod_info:
            return None
        
        # SSH info is typically in the RunPod console
        # This is a placeholder - you'll need to get it from the console
        machine_id = pod_info.get('machine', {}).get('machineId', '')
        return f"ssh root@{machine_id}.runpod.net -p <port>"
    
    def print_pod_summary(self):
        """Print a summary of all pods"""
        pods_data = self.list_pods()
        pods = pods_data.get('data', {}).get('myself', {}).get('pods', [])
        
        print(f"\n📊 Found {len(pods)} pod(s):\n")
        
        for pod in pods:
            print(f"Pod ID: {pod['id']}")
            print(f"  Name: {pod.get('name', 'N/A')}")
            print(f"  Status: {pod.get('desiredStatus', 'N/A')}")
            
            # GPU info
            gpu = pod.get('runtime', {}).get('gpu', {})
            if gpu:
                print(f"  GPU: {gpu.get('id', 'N/A')}")
                print(f"  GPU Util: {gpu.get('gpuUtilPercent', 0)}%")
                print(f"  Memory Util: {gpu.get('memoryUtilPercent', 0)}%")
            
            # Ports
            ports = pod.get('runtime', {}).get('ports', [])
            if ports:
                print("  Ports:")
                for port in ports:
                    if port.get('privatePort') == 8888:
                        print(f"    Jupyter: http://<pod>.runpod.net:{port.get('publicPort')}")
            
            print()


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python runpod_helper.py <api_key>")
        print("\nExample:")
        print("  python runpod_helper.py rpa_YOUR_API_KEY_HERE")
        sys.exit(1)
    
    api_key = sys.argv[1]
    helper = RunPodHelper(api_key)
    
    print("🔍 Checking RunPod pods...")
    helper.print_pod_summary()

