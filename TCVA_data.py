"""Pure-text multimodal inputs; no dependency on image-derived label JSONs."""

import torch
import pandas as pd
from torch.utils.data import Dataset
from vimacsa_dataset import MACSADataset
from baseline_data import labels_for
from linguistic_features import vector


class Content2Dataset(Dataset):
    def __init__(
        self,
        records,
        tokenizer,
        preprocess,
        image_dir,
        roi_csv,
        num_imgs,
        num_rois,
        label_field="text_label",
        feature_config=None,
        normalized_texts=None,
    ):
        self.feature_config = feature_config
        self.records = records
        self.image_dir = image_dir
        self.raw = [r["comment"] for r in records]
        rows = []
        if normalized_texts is not None and len(normalized_texts) != len(records):
            raise ValueError("Processed and raw record counts differ")
        for index, r in enumerate(records):
            labels_for(r, label_field)
            rows.append(
                dict(
                    comment=(
                        preprocess.segment_normalized(normalized_texts[index])
                        if normalized_texts is not None
                        else preprocess(r["comment"])
                    ),
                    list_img=r.get("list_img", []),
                    text_label=[],
                    text_img_label=r[label_field],
                )
            )
        frame = pd.DataFrame(rows, columns=["comment", "list_img", "text_label", "text_img_label"])
        if any(r["list_img"] for r in rows):
            coords = pd.read_csv(roi_csv)
            coords["file_name"] = coords["file_name"] + ".png"
        else:
            coords = pd.DataFrame(columns=["file_name", "x1", "x2", "y1", "y2"])
        self.base = MACSADataset(
            frame,
            tokenizer,
            str(image_dir),
            coords,
            {},
            {},
            num_imgs,
            num_rois,
            text_encoder="phobert",
            visual_text_aux=False,
        )

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        batch = self.base[index]
        # Optional pre-cropped ROI files can exist without a global image.
        # Missing declared files remain errors, never silent modality dropout.
        independent = self.records[index].get("roi_files", [])
        if independent:
            from pathlib import Path
            from torchvision.io import read_image, ImageReadMode

            batch = list(batch)
            batch[1], batch[2] = batch[1].clone(), batch[2].clone()
            used = set()
            for entry in independent:
                slot, region = entry.get("image_slot", 0), entry.get("roi_slot", 0)
                if not (0 <= slot < batch[1].shape[0] and 0 <= region < batch[1].shape[1]):
                    raise ValueError("Independent ROI slot outside configured dimensions")
                if (slot, region) in used:
                    raise ValueError("Duplicate independent ROI slot")
                used.add((slot, region))
                box = torch.tensor(entry["box"], dtype=torch.float32)
                if (
                    box.shape != (4,)
                    or not torch.isfinite(box).all()
                    or not (0 <= box[0] < box[1] <= 1 and 0 <= box[2] < box[3] <= 1)
                ):
                    raise ValueError("ROI box must be normalized [x1,x2,y1,y2]")
                crop = read_image(str(Path(self.image_dir) / entry["file"]), mode=ImageReadMode.RGB)
                batch[1][slot, region] = self.base.transform(crop)
                batch[2][slot, region] = box
            batch = tuple(batch)
        if self.feature_config is not None:
            return (
                *batch,
                torch.tensor(vector(self.raw[index], self.feature_config), dtype=torch.float32),
            )
        return batch
