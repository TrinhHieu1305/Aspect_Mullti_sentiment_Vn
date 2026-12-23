"""One real training sample, six aspects, backward and checkpoint roundtrip."""
import argparse
import json
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-path', default='phobert-base-v2')
    p.add_argument('--vncorenlp-dir', default='VnCoreNLP-master')
    p.add_argument('--data-dir', default='.')
    p.add_argument('--image-dir', default='image/image')
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    p.add_argument('--noise_normalization', choices=['off', 'rules_v3'], default='off')
    a = p.parse_args()
    import torch
    from fcmf_text import build_phobert_text, validate_checkpoint
    from phobert_resnet_runtime import build_models, dataset, features, forward_aspect
    tokenizer, segmenter, metadata = build_phobert_text(a.model_path, a.vncorenlp_dir, 'cache/phobert_resnet_text',
                                                       noise_normalization=a.noise_normalization)
    records = json.loads((Path(a.data_dir) / 'train.json').read_text(encoding='utf-8'))[:1]
    ds = dataset(a.data_dir, a.image_dir, records, tokenizer, segmenter, 7, 4)
    model, img, roi = build_models(a.model_path, 7, 4, a.device)
    model.train()
    img.train()
    roi.train()
    encoded = features(next(iter(torch.utils.data.DataLoader(ds, batch_size=1))), img, roi, a.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    for aspect in range(6):
        logits = forward_aspect(model, encoded, aspect)
        assert logits.shape == (1, 4) and torch.isfinite(logits).all()
        loss = torch.nn.functional.cross_entropy(logits, encoded[7][:, aspect])
        assert torch.isfinite(loss)
        loss.backward()
    for module in (model.bert, model.classifier, model.mm_attention):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert any(torch.count_nonzero(g) for g in grads)
    assert all(p.grad is None for m in (img, roi) for p in m.parameters())
    optimizer.step()
    model.eval()
    with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
        before = forward_aspect(model, encoded, 0)
        path = Path(tmp) / 'checkpoint.pt'
        torch.save({'model_state_dict': model.state_dict(), 'text_metadata': metadata}, path)
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        validate_checkpoint(checkpoint, metadata)
        model.load_state_dict(checkpoint['model_state_dict'])
        torch.testing.assert_close(before, forward_aspect(model, encoded, 0))
    print('PASS: real PhoBERT/ResNet sample, six aspects, gradients, optimizer and checkpoint roundtrip')


if __name__ == '__main__':
    main()
