#!/usr/bin/env python3
"""
Script để download tất cả packages cần thiết vào wheelhouse
Tương thích với Windows và có thể chạy offline trên server
"""

import subprocess
import sys
import os

def run_command(cmd, description):
    """Chạy command và in kết quả"""
    print(f"\n{'='*60}")
    print(f"🔄 {description}")
    print(f"{'='*60}")
    print(f"Command: {' '.join(cmd)}\n")
    
    result = subprocess.run(cmd, capture_output=False, text=True)
    
    if result.returncode == 0:
        print(f"\n✅ {description} - SUCCESS")
    else:
        print(f"\n⚠️ {description} - FAILED (exit code: {result.returncode})")
        print("Continuing with next step...")
    
    return result.returncode

def main():
    """Main function"""
    wheelhouse = "wheelhouse"
    
    # Tạo thư mục wheelhouse nếu chưa có
    if not os.path.exists(wheelhouse):
        os.makedirs(wheelhouse)
        print(f"✅ Created {wheelhouse} directory")
    else:
        print(f"✅ {wheelhouse} directory exists")
    
    # Step 1: Download PyTorch và torchvision từ PyTorch wheels
    print("\n" + "="*60)
    print("STEP 1: Download PyTorch + TorchVision (CUDA 11.8)")
    print("="*60)
    
    pytorch_cmd = [
        sys.executable, "-m", "pip", "download",
        "--index-url", "https://download.pytorch.org/whl/cu118",
        "--extra-index-url", "https://pypi.tuna.tsinghua.edu.cn/simple",
        "--dest", wheelhouse,
        "torch==2.1.2+cu118",
        "torchvision==0.16.2+cu118"
    ]
    
    run_command(pytorch_cmd, "Downloading PyTorch + TorchVision")
    
    # Step 2: Download packages từ requirements.txt (bỏ qua packages có lỗi)
    print("\n" + "="*60)
    print("STEP 2: Download packages from requirements.txt")
    print("="*60)
    
    # Đọc requirements.txt
    with open("requirements.txt", "r") as f:
        packages = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    
    print(f"Found {len(packages)} packages in requirements.txt")
    
    # Download từng package một để tránh lỗi block toàn bộ
    success_count = 0
    failed_packages = []
    
    for package in packages:
        print(f"\n📦 Downloading: {package}")
        
        cmd = [
            sys.executable, "-m", "pip", "download",
            "--index-url", "https://pypi.tuna.tsinghua.edu.cn/simple",
            "--dest", wheelhouse,
            package
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            print(f"   ✅ Success")
            success_count += 1
        else:
            print(f"   ⚠️ Failed")
            failed_packages.append(package)
            
            # Thử download từ PyPI chính
            print(f"   🔄 Retry from main PyPI...")
            cmd_retry = [
                sys.executable, "-m", "pip", "download",
                "--dest", wheelhouse,
                package
            ]
            
            result_retry = subprocess.run(cmd_retry, capture_output=True, text=True)
            
            if result_retry.returncode == 0:
                print(f"   ✅ Success from PyPI main")
                success_count += 1
                failed_packages.remove(package)
            else:
                print(f"   ❌ Failed from both sources")
    
    # Summary
    print("\n" + "="*60)
    print("📊 DOWNLOAD SUMMARY")
    print("="*60)
    print(f"✅ Successfully downloaded: {success_count}/{len(packages)} packages")
    
    if failed_packages:
        print(f"\n⚠️ Failed packages ({len(failed_packages)}):")
        for pkg in failed_packages:
            print(f"   - {pkg}")
        print("\nNote: Failed packages may need to be built from source on the target server.")
    else:
        print("\n🎉 All packages downloaded successfully!")
    
    # List downloaded files
    print("\n" + "="*60)
    print(f"📁 Downloaded files in {wheelhouse}/")
    print("="*60)
    
    files = os.listdir(wheelhouse)
    print(f"Total files: {len(files)}")
    
    whl_files = [f for f in files if f.endswith('.whl')]
    tar_files = [f for f in files if f.endswith('.tar.gz') or f.endswith('.zip')]
    
    print(f"  - .whl files: {len(whl_files)}")
    print(f"  - source files: {len(tar_files)}")
    
    print("\n✅ Download complete! You can now transfer the wheelhouse folder to your GPU server.")
    print("\nOn GPU server, install with:")
    print(f"  pip install --no-index --find-links=wheelhouse -r requirements.txt")
    print(f"  pip install --no-index --find-links=wheelhouse torch torchvision")

if __name__ == "__main__":
    main()
