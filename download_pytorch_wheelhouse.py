#!/usr/bin/env python3
"""
Script download PyTorch vào wheelhouse với tính năng resume và retry
Dùng cho môi trường có network không ổn định
"""

import subprocess
import sys
import os
import time

def download_with_retry(package, index_url, dest, max_retries=3):
    """Download package với retry logic"""
    
    for attempt in range(1, max_retries + 1):
        print(f"\n[*] Attempt {attempt}/{max_retries}: {package}")
        
        cmd = [
            sys.executable, "-m", "pip", "download",
            "--index-url", index_url,
            "--dest", dest,
            "--timeout", "600",
            "--retries", "10",
            package
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            print(f"[OK] Success!")
            return True
        else:
            print(f"[!] Attempt {attempt} failed")
            if attempt < max_retries:
                wait_time = 5 * attempt
                print(f"    Waiting {wait_time} seconds before retry...")
                time.sleep(wait_time)
            else:
                print(f"[X] All {max_retries} attempts failed")
                print(f"Error: {result.stderr[:500]}")
                return False
    
    return False

def main():
    wheelhouse = "wheelhouse"
    
    # Ensure wheelhouse exists
    os.makedirs(wheelhouse, exist_ok=True)
    
    print("="*60)
    print("PyTorch Wheelhouse Download for CUDA 11.8")
    print("="*60)
    
    # PyTorch download URLs (từ nhanh đến chậm)
    pytorch_mirrors = [
        {
            "name": "PyTorch Official (Cloudflare CDN)",
            "url": "https://download.pytorch.org/whl/cu118",
            "packages": [
                "torch==2.2.0+cu118",
                "torchvision==0.17.0+cu118"
            ]
        },
        {
            "name": "Tsinghua Mirror (China)",
            "url": "https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cu118/",
            "packages": [
                "torch==2.2.0+cu118",
                "torchvision==0.17.0+cu118"
            ]
        }
    ]
    
    success = False
    
    for mirror in pytorch_mirrors:
        print(f"\n{'='*60}")
        print(f"Trying mirror: {mirror['name']}")
        print(f"{'='*60}")
        
        all_success = True
        
        for package in mirror['packages']:
            if not download_with_retry(package, mirror['url'], wheelhouse):
                all_success = False
                break
        
        if all_success:
            success = True
            print(f"\n[OK] Successfully downloaded all packages from {mirror['name']}")
            break
        else:
            print(f"\n[!] Failed to download from {mirror['name']}, trying next mirror...")
    
    if not success:
        print("\n" + "="*60)
        print("[X] FAILED TO DOWNLOAD PYTORCH")
        print("="*60)
        print("\nAlternative options:")
        print("1. Download manually from: https://download.pytorch.org/whl/cu118/")
        print("   - torch-2.2.0+cu118-cp312-cp312-win_amd64.whl")
        print("   - torchvision-0.17.0+cu118-cp312-cp312-win_amd64.whl")
        print("2. Use CPU version: pip download torch torchvision")
        print("3. Download on GPU server directly with stable connection")
        return 1
    
    # List downloaded files
    print("\n" + "="*60)
    print("[>] Wheelhouse contents")
    print("="*60)
    
    files = sorted(os.listdir(wheelhouse))
    
    torch_files = [f for f in files if 'torch' in f.lower()]
    other_files = [f for f in files if 'torch' not in f.lower()]
    
    print(f"\nPyTorch files ({len(torch_files)}):")
    for f in torch_files:
        size_mb = os.path.getsize(os.path.join(wheelhouse, f)) / (1024*1024)
        print(f"  - {f} ({size_mb:.1f} MB)")
    
    print(f"\nOther packages: {len(other_files)} files")
    
    print("\n[OK] Download complete!")
    print("\n[>] To install on GPU server:")
    print("  pip install --no-index --find-links=wheelhouse torch torchvision")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
