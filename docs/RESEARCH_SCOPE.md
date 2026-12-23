# Research scope and thesis comparison assets

This cleanup keeps the implementation and evidence for both research topics.

| Retained group | Thesis purpose |
|---|---|
| C0-C4 text experiments, normalization, augmentation, consistency and linguistic features | Content 1 and component ablations |
| F0-F5, FCMF, text-centric/visual-assisted fusion and ROI geometry | Content 2 and multimodal baselines |
| Text-only and legacy FCMF runners, inference and preprocessing assets | Reproduction and fair comparison |
| Original train/dev/test, ROI/image labels and original caption data | Data provenance; originals are not modified |
| output/, archive/logs, archive/reports, original notebook, review_step2 | Existing results, predictions, checkpoints and validation evidence |
| Differing historical patches and archived source snapshot | Reproducibility of earlier code/results |
| Environments, model caches, pretrained weights and worktrees | Existing runtime and development history |

Removed: the unrelated SIMS text/video/audio regression train.py; a commented-out
runner; a patch ZIP whose contents exactly match retained files; generated
source-tree Python bytecode. The exact paths, reasons and pre-deletion SHA-256
are recorded in CLEANUP_MANIFEST_20261202.json. No recursive deletion of archive,
output, model, environment or data directories was performed.

## Comparison tables to retain for the thesis

1. Content 1: C0-C4, per-aspect Precision/Recall/F1, mean/std over seeds.
2. Content 1 robustness: noise type/severity and F1 drop from the clean split.
3. Content 2: F0-F5 versus text-only/FCMF with matching seed/split/protocol.
4. Content 2 ablations: image/ROI removal, shuffled/zero visuals, reliability
   and modality dropout; report where visual support helps or harms.
5. Training cost: elapsed time, peak VRAM and parameter counts when measured.

Keep legacy observed-union metrics separate from vi-sentiment-fixed4-v1.
Keep text_label and text_img_label experiments explicitly distinguished.
Do not fill missing experiments from smoke tests or historical incompatible runs.
This cleanup does not train models or create new scientific results.
