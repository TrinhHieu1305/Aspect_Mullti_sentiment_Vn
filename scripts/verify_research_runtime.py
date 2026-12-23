"""Check real dependencies, local assets and dataset before GPU experiments."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phobert_common.local_assets import validate_model_folder
from phobert_common.config import file_hash


def inspect_runtime(data_dir, image_dir, model_dir, vncorenlp_dir):
    checks = {}
    for module in ['torch', 'torchvision', 'transformers', 'py_vncorenlp', 'jnius', 'numpy', 'pandas', 'sklearn']:
        checks['package_' + module] = dict(ok=importlib.util.find_spec(module) is not None)
    for name, directory, kind in [('phobert', model_dir, 'text'), ('vncorenlp', vncorenlp_dir, 'vncorenlp')]:
        try:
            validate_model_folder(directory, kind)
            weight = Path(directory) / 'pytorch_model.bin'
            if weight.is_file():
                with weight.open('rb') as stream:
                    is_zip = stream.read(2) == b'PK'
                if is_zip:
                    with zipfile.ZipFile(weight) as archive:
                        if archive.testzip() is not None:
                            raise ValueError('Model archive failed CRC check')
            checks[name] = dict(ok=True, path=str(directory))
        except (ValueError, OSError, zipfile.BadZipFile) as exc:
            checks[name] = dict(ok=False, path=str(directory), error=str(exc))
    java = shutil.which('java')
    checks['java'] = dict(ok=False, path=java)
    if java:
        try:
            result = subprocess.run([java, '-version'], capture_output=True, text=True, timeout=15)
            checks['java'].update(ok=result.returncode == 0, version=result.stderr.strip())
        except (OSError, subprocess.TimeoutExpired) as exc:
            checks['java']['error'] = str(exc)
    referenced, split_hashes = set(), {}
    try:
        for split in ['train', 'dev', 'test']:
            path = Path(data_dir) / (split + '.json')
            records = json.loads(path.read_text(encoding='utf-8'))
            split_hashes[split] = file_hash(path)
            referenced.update(name for row in records for name in row['list_img'])
        missing = sorted(name for name in referenced if not (Path(image_dir) / name).is_file())
        checks['dataset_images'] = dict(ok=not missing, directory=str(image_dir), unique_referenced=len(referenced),
                                       missing_count=len(missing), missing_examples=missing[:10])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        checks['dataset_images'] = dict(ok=False, error=str(exc))
    for name in ['roi_data.csv', 'resnet152_image_label.json', 'resnet152_roi_label.json']:
        checks[name] = dict(ok=(Path(data_dir) / name).is_file())
    # Actually import the binaries and launch a CUDA kernel, in a subprocess.
    checks['torchvision_cuda_probe'] = dict(ok=False, error='torch/torchvision missing')
    if checks['package_torch']['ok'] and checks['package_torchvision']['ok']:
        code = """import json,torch,torchvision
assert torch.cuda.is_available(), 'CUDA unavailable'
x=torch.ones(2,2,device='cuda'); y=x@x; torch.cuda.synchronize()
assert y.sum().item()==8
print(json.dumps(dict(torch=torch.__version__,torchvision=torchvision.__version__,gpu=torch.cuda.get_device_name(0),vram_bytes=torch.cuda.get_device_properties(0).total_memory)))
"""
        try:
            result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=40)
            checks['torchvision_cuda_probe'] = dict(ok=result.returncode == 0, stdout=result.stdout.strip(), stderr=result.stderr.strip())
        except (OSError, subprocess.TimeoutExpired) as exc:
            checks['torchvision_cuda_probe'] = dict(ok=False, error=str(exc))
    gpu = shutil.which('nvidia-smi')
    hardware = 'nvidia-smi unavailable'
    if gpu:
        try:
            result = subprocess.run([gpu, '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=15)
            hardware = result.stdout.strip() if result.returncode == 0 else result.stderr.strip() or 'nvidia-smi failed'
        except (OSError, subprocess.TimeoutExpired) as exc:
            hardware = str(exc)
    return dict(python=sys.executable, checks=checks, dataset_sha256=split_hashes, gpu_hardware=hardware,
                ready_for_full_pipeline=all(c['ok'] for c in checks.values()),
                limitations='Readiness does not prove sufficient VRAM, successful training or better F1. Image decoding is checked separately by check_data.py --verify-images.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=ROOT)
    p.add_argument('--image-dir', type=Path, default=ROOT / 'image/image')
    p.add_argument('--model-dir', type=Path, default=ROOT / 'phobert-base-v2')
    p.add_argument('--vncorenlp-dir', type=Path, default=ROOT / 'VnCoreNLP-master')
    p.add_argument('--output', type=Path, default=ROOT / 'reports/noise_v3/runtime_readiness.json')
    a = p.parse_args()
    report = inspect_runtime(a.data_dir, a.image_dir, a.model_dir, a.vncorenlp_dir)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0 if report['ready_for_full_pipeline'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
