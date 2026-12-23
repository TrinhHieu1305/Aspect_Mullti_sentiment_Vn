"""Synthetic optimizer/transfer/missing-modality smoke, never research F1."""

import argparse
import copy
import json
from pathlib import Path
import sys
import tempfile
from contextlib import nullcontext

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from transformers import RobertaConfig, RobertaModel
from baseline_data import ASPECTS
from content2_model import Content2Model, transfer_text_checkpoint
from linguistic_features import fit_config, vector
from text_only import TextOnlyClassifier


def smoke(device, fp16=False):
    torch.set_num_threads(1)
    torch.manual_seed(19)
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if fp16 and device.type != "cuda":
        raise ValueError("FP16 smoke requires CUDA")
    fc = fit_config(["không sạch", "rất tốt"])
    encoder = RobertaModel(
        RobertaConfig(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=64,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
    )
    source = TextOnlyClassifier(encoder=encoder, feature_config=fc).to(device).eval()
    identity = dict(
        format="phobert-text-only-v3",
        label_field="text_label",
        aspects=ASPECTS,
        config=encoder.config.to_dict(),
        vocab="synthetic",
        merges="synthetic",
        max_length=170,
        preprocessing={},
        linguistic_features=fc,
    )
    checks = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "synthetic_text.pth"
        torch.save(
            dict(
                text_metadata=identity,
                model_state_dict=source.state_dict(),
                training_config={
                    "consistency_learning": True,
                    "consistency_weight": 1.0,
                },
                consistency_evidence={"pair_mask": 1},
            ),
            path,
        )
        for name, options in [
            ("full", {}),
            ("no_aspect", {"disable_aspect": True}),
            ("fixed", {"disable_adaptive_fusion": True}),
            ("no_reliability", {"disable_reliability": True}),
            ("no_dropout", {"disable_modality_dropout": True}),
            ("image_only", {"disable_roi": True}),
            ("roi_only", {"disable_image": True}),
            ("text_only", {"disable_image": True, "disable_roi": True}),
        ]:
            model = (
                Content2Model(
                    None,
                    "F5",
                    encoder=copy.deepcopy(encoder),
                    feature_config=fc,
                    aspect_attention=True,
                    **options,
                )
                .to(device)
                .eval()
            )
            transfer_text_checkpoint(model, path, identity, "text_label")
            ids = torch.randint(4, 64, (1, 6, 16), device=device)
            mask = torch.ones_like(ids)
            cues = torch.tensor([vector("không sạch", fc)], device=device)
            batch = [
                torch.randn(1, 1, 49, 2048, device=device),
                torch.randn(1, 1, 2, 2048, device=device),
                torch.tensor([0.0, 0.5, 0.0, 0.5], device=device).expand(1, 1, 2, 4),
                ids,
                torch.zeros_like(ids),
                mask,
                torch.ones(1, 6, 219, device=device),
                torch.zeros(1, 6, dtype=torch.long, device=device),
                torch.ones(1, 1, dtype=torch.bool, device=device),
                torch.ones(1, 1, 2, dtype=torch.bool, device=device),
                cues,
            ]
            with torch.no_grad():
                reference = source(ids, mask, linguistic_features=cues)
                model.support = "no_visual"
                for aspect in range(6):
                    torch.testing.assert_close(
                        model(batch, aspect)[0], reference[:, aspect], rtol=0, atol=1e-6
                    )
                for support in ("full", "no_image", "no_roi", "no_visual"):
                    model.support = support
                    logits, diag = model(batch, 0)
                    assert torch.isfinite(logits).all()
                    if support == "no_visual":
                        assert diag["gates"].count_nonzero() == 0
            model.support = "full"
            model.train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            scaler = torch.cuda.amp.GradScaler() if fp16 else None
            before = model.classifier.weight.detach().clone()
            for step in range(2):
                optimizer.zero_grad()
                with (
                    torch.autocast(device_type="cuda", dtype=torch.float16)
                    if fp16
                    else nullcontext()
                ):
                    loss = sum(
                        torch.nn.functional.cross_entropy(
                            model(batch, a)[0], batch[7][:, a]
                        )
                        for a in range(6)
                    )
                assert torch.isfinite(loss)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                assert all(
                    torch.isfinite(p.grad).all()
                    for p in model.parameters()
                    if p.grad is not None
                )
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
            assert not torch.equal(before, model.classifier.weight)
            model.eval()
            expected = model(batch, 0)[0].detach()
            checkpoint = Path(folder) / "model.pth"
            torch.save(model.state_dict(), checkpoint)
            model.load_state_dict(
                torch.load(checkpoint, weights_only=True, map_location=device),
                strict=True,
            )
            torch.testing.assert_close(model(batch, 0)[0], expected)
            checks.append(name)
    return dict(
        status="passed",
        device=str(device),
        fp16=fp16,
        configurations=checks,
        limitation="Random tiny RoBERTa, synthetic visual features/labels; no pretrained training or research F1",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--output", required=True)
    p.add_argument("--fp16", action="store_true")
    a = p.parse_args()
    result = smoke(a.device, a.fp16)
    path = Path(a.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))
