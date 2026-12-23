"""Shared real-data smoke test and prediction helpers for PhoBERT + ResNet."""
import json
from pathlib import Path
import torch
from fcmf_text import build_phobert_text, validate_checkpoint


def build_models(model_path, num_imgs, num_rois, device, pretrained_cnn=True, fusion_mode='baseline', text_encoder='phobert'):
    from torchvision.models import resnet152, ResNet152_Weights
    from fcmf_framework.fcmf_modeling import FCMF
    from fcmf_framework.resnet_utils import myResNetImg, myResNetRoI
    model = FCMF(model_path, num_imgs=num_imgs, num_roi=num_rois, text_encoder=text_encoder, fusion_mode=fusion_mode).to(device)
    weights = ResNet152_Weights.IMAGENET1K_V2 if pretrained_cnn else None
    img = myResNetImg(resnet152(weights=weights), False, device).to(device)
    roi = myResNetRoI(resnet152(weights=weights), False, device).to(device)
    return model, img, roi


def dataset(data_dir, image_dir, records, tokenizer, segmenter, num_imgs, num_rois, text_encoder='phobert', visual_text_aux=True, label_field='text_img_label'):
    import pandas as pd
    from vimacsa_dataset import MACSADataset
    root = Path(data_dir)
    frame = pd.DataFrame(records)
    # MACSADataset uses positional columns; never inherit JSON key ordering.
    if 'text_label' not in frame:
        frame['text_label'] = [[] for _ in records]
    if 'text_img_label' not in frame:
        frame['text_img_label'] = [[] for _ in records]
    selected_labels = frame[label_field].copy()
    frame = frame[['comment', 'list_img', 'text_label', 'text_img_label']].copy()
    frame['text_img_label'] = selected_labels
    frame['comment'] = frame['comment'].apply(segmenter)
    coords = pd.read_csv(root / 'roi_data.csv')
    coords['file_name'] = coords['file_name'] + '.png'
    labels = [json.loads((root / name).read_text(encoding='utf-8')) for name in
              ('resnet152_image_label.json', 'resnet152_roi_label.json')]
    return MACSADataset(frame, tokenizer, image_dir, coords, *labels, num_imgs, num_rois, text_encoder=text_encoder, visual_text_aux=visual_text_aux)


def features(batch, img, roi, device):
    pixels, crops, coords, ids, types, mask, added, labels = [t.to(device) for t in batch]
    with torch.no_grad():
        images = torch.stack([img(pixels[:, i].float()).flatten(2).transpose(1, 2)
                              for i in range(pixels.shape[1])], dim=1)
        regions = torch.stack([torch.stack([roi(crops[:, i, r].float())
                               for r in range(crops.shape[2])], dim=1)
                               for i in range(crops.shape[1])], dim=1)
    return images, regions, coords, ids, types, mask, added, labels, pixels.abs().sum((2,3,4)).ne(0), crops.abs().sum((3,4,5)).ne(0)


def forward_aspect(model, encoded, aspect):
    images, regions, coords, ids, types, mask, added, _, image_mask, roi_mask = encoded
    return model(ids[:, aspect], images, regions, coords, types[:, aspect],
                 mask[:, aspect], added[:, aspect],
                 aspect_ids=torch.full((ids.size(0),), aspect, dtype=torch.long, device=ids.device),
                 image_mask=image_mask, roi_mask=roi_mask)


def load_run(run_dir, device, model_path=None, vncorenlp_dir=None):
    root = Path(run_dir)
    cfg = json.loads((root / 'run_config.json').read_text(encoding='utf-8'))
    model_path = model_path or cfg['pretrained_model']
    if cfg.get('text_encoder', 'phobert') == 'phobert':
        tokenizer, segmenter, metadata = build_phobert_text(
            model_path, vncorenlp_dir or cfg['vncorenlp_dir'], cfg['text_cache_dir'], root / 'tokenizer',
            noise_normalization=cfg.get('noise_normalization', 'off'))
        metadata.update(num_imgs=cfg['num_imgs'], num_rois=cfg['num_rois'], aspects=cfg['list_aspect'])
    else:
        from transformers import AutoTokenizer
        from text_preprocess import TextNormalize, convert_unicode
        from underthesea import text_normalize
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        normalizer = TextNormalize()
        segmenter = lambda text: normalizer.normalize(text_normalize(convert_unicode(text)))
        metadata = None
    if cfg.get('fusion_mode') == 'text_assisted':
        metadata.update(label_field=cfg['label_field'], visual_text_aux=False, visual_dropout=0.2)
    if cfg.get('fusion_mode', 'baseline') != 'baseline':
        metadata['fusion_mode'] = cfg['fusion_mode']
    models = build_models(model_path, cfg['num_imgs'], cfg['num_rois'], device, pretrained_cnn=False, fusion_mode=cfg.get('fusion_mode', 'baseline'), text_encoder=cfg.get('text_encoder', 'phobert'))
    for model, name in zip(models, ('fcmf', 'resimg', 'resroi')):
        checkpoint = torch.load(root / f"seed_{cfg['seed']}_{name}_model.pth", map_location='cpu', weights_only=True)
        validate_checkpoint(checkpoint, metadata)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
    return cfg, tokenizer, segmenter, models
