"""Predict JSON records containing comment and list_img, using prepared RoI/labels."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', required=True)
    p.add_argument('--input', required=True, help='JSON array with comment and list_img')
    p.add_argument('--output', required=True)
    p.add_argument('--data-dir', default='.')
    p.add_argument('--image-dir', default='image/image')
    p.add_argument('--model-path')
    p.add_argument('--vncorenlp-dir')
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    a = p.parse_args()
    import torch
    from phobert_resnet_runtime import load_run, dataset, features, forward_aspect
    cfg, tokenizer, segmenter, (model, img, roi) = load_run(a.run_dir, a.device, a.model_path, a.vncorenlp_dir)
    records = json.loads(Path(a.input).read_text(encoding='utf-8'))
    if not records:
        raise ValueError('Input records must be nonempty')
    ds = dataset(a.data_dir, a.image_dir, records, tokenizer, segmenter, cfg['num_imgs'], cfg['num_rois'],
                 use_surface_features=cfg.get('surface_features', False))
    output = []
    polarity = ['None', 'Negative', 'Neutral', 'Positive']
    with torch.no_grad():
        for batch in torch.utils.data.DataLoader(ds, batch_size=1):
            encoded = features(batch, img, roi, a.device)
            output.append({asp: polarity[forward_aspect(model, encoded, i).argmax(-1).item()]
                           for i, asp in enumerate(cfg['list_aspect'])})
    with Path(a.output).open('x', encoding='utf-8') as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
