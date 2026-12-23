#!/usr/bin/env python3
"""
Check wheelhouse status and provide next steps
"""

import os
import sys

def format_size(bytes):
    """Format bytes to human readable"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes < 1024.0:
            return f"{bytes:.1f} {unit}"
        bytes /= 1024.0
    return f"{bytes:.1f} TB"

def main():
    wheelhouse = "wheelhouse"
    
    if not os.path.exists(wheelhouse):
        print("[!] Wheelhouse directory not found!")
        print("Run: python download_packages.py")
        return 1
    
    files = os.listdir(wheelhouse)
    
    print("="*70)
    print("WHEELHOUSE STATUS CHECK")
    print("="*70)
    
    # Categorize files
    torch_files = [f for f in files if 'torch' in f.lower() and f.endswith('.whl')]
    transformers_files = [f for f in files if 'transformers' in f.lower()]
    other_wheels = [f for f in files if f.endswith('.whl') and 'torch' not in f.lower() and 'transformers' not in f.lower()]
    source_files = [f for f in files if f.endswith('.tar.gz') or f.endswith('.zip')]
    
    print(f"\n[>] Total files: {len(files)}")
    print(f"    - .whl files: {len([f for f in files if f.endswith('.whl')])}")
    print(f"    - source files: {len(source_files)}")
    
    # Calculate total size
    total_size = sum(os.path.getsize(os.path.join(wheelhouse, f)) for f in files)
    print(f"    - Total size: {format_size(total_size)}")
    
    print("\n" + "-"*70)
    print("PyTorch Status")
    print("-"*70)
    
    if torch_files:
        for f in torch_files:
            size = os.path.getsize(os.path.join(wheelhouse, f))
            print(f"  [+] {f}")
            print(f"      Size: {format_size(size)}")
            
            # Check if it's CUDA version
            if 'cu118' in f or 'cu121' in f:
                print(f"      Type: CUDA version [OK]")
                cuda_ok = True
            else:
                print(f"      Type: CPU version [!]")
                print(f"      >> Need CUDA version for GPU training!")
                cuda_ok = False
    else:
        print("  [X] No PyTorch found!")
        cuda_ok = False
    
    print("\n" + "-"*70)
    print("Other Key Packages")
    print("-"*70)
    
    required_packages = [
        'transformers', 'sentencepiece', 'numpy', 'pandas',
        'pillow', 'opencv', 'ultralytics', 'matplotlib'
    ]
    
    found_packages = []
    missing_packages = []
    
    for pkg in required_packages:
        found = any(pkg in f.lower() for f in files)
        if found:
            found_packages.append(pkg)
            file_name = next(f for f in files if pkg in f.lower() and f.endswith('.whl'))
            print(f"  [+] {pkg}: {file_name}")
        else:
            missing_packages.append(pkg)
            print(f"  [-] {pkg}: NOT FOUND")
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    all_ok = True
    
    if not cuda_ok:
        print("\n[!] PyTorch CUDA version missing")
        print("    Current: CPU version (~120MB)")
        print("    Need: torch==2.2.0+cu118 (~2.7GB)")
        all_ok = False
    else:
        print("\n[OK] PyTorch CUDA version found")
    
    if len(found_packages) >= len(required_packages) - 1:  # Allow 1 missing
        print(f"[OK] Core packages: {len(found_packages)}/{len(required_packages)}")
    else:
        print(f"[!] Core packages: {len(found_packages)}/{len(required_packages)}")
        print(f"    Missing: {', '.join(missing_packages)}")
        all_ok = False
    
    # Next steps
    print("\n" + "="*70)
    print("NEXT STEPS")
    print("="*70)
    
    if all_ok:
        print("\n[OK] Wheelhouse is ready!")
        print("\nTo install on GPU server:")
        print("  pip install --no-index --find-links=wheelhouse torch torchvision")
        print("  pip install --no-index --find-links=wheelhouse -r requirements.txt")
    else:
        print("\n[!] Wheelhouse needs more packages")
        
        if not cuda_ok:
            print("\n1. Download PyTorch CUDA version:")
            print("   OPTION A (On GPU server - RECOMMENDED):")
            print("     pip download --index-url https://download.pytorch.org/whl/cu118 \\")
            print("       --dest wheelhouse torch==2.2.0+cu118 torchvision==0.17.0+cu118")
            
            print("\n   OPTION B (Manual download):")
            print("     Visit: https://download.pytorch.org/whl/cu118/")
            print("     Download: torch-2.2.0+cu118-cp312-cp312-win_amd64.whl")
            print("     Copy to: wheelhouse/")
        
        if missing_packages:
            print(f"\n2. Download missing packages:")
            for pkg in missing_packages:
                print(f"     pip download --dest wheelhouse {pkg}")
    
    print("\n" + "="*70)
    print("For detailed guide, see: docs/history/WHEELHOUSE_GUIDE.md")
    print("="*70)
    
    return 0 if all_ok else 1

if __name__ == "__main__":
    sys.exit(main())
