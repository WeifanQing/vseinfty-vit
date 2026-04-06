import os
from typing import Dict
import ast
import random
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class Flickr30KCLIPDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        image_root: str,
        split: str,
        image_transform=None,
        sample_one_caption_per_image: bool = False,
    ):
        self.csv_path = csv_path
        self.image_root = image_root
        self.split = split
        self.image_transform = image_transform
        self.sample_one_caption_per_image = sample_one_caption_per_image

        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"csv not found: {self.csv_path}")

        if not os.path.exists(self.image_root):
            raise FileNotFoundError(f"image_root not found: {self.image_root}")

        df = pd.read_csv(self.csv_path)

        required_cols = ["raw", "split", "filename", "img_id"]
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"missing required column: {col}")

        self.df = df[df["split"] == self.split].reset_index(drop=True)

        if len(self.df) == 0:
            raise ValueError(f"no samples found for split={self.split}")

        self.samples = []

        if not self.sample_one_caption_per_image:
            for _, row in self.df.iterrows():
                captions = row["raw"]

                if isinstance(captions, str):
                    captions = ast.literal_eval(captions)

                for cap_idx, caption in enumerate(captions):
                    self.samples.append({
                        "caption": caption,
                        "filename": row["filename"],
                        "img_id": int(row["img_id"]),
                        "split": row["split"],
                        "cap_id": cap_idx,
                    })

            if len(self.samples) == 0:
                raise ValueError(f"no flattened samples found for split={self.split}")
    
    def __len__(self):
        if self.sample_one_caption_per_image:
            return len(self.df)
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict:
        if self.sample_one_caption_per_image:
            row = self.df.iloc[index]

            captions = row["raw"]
            if isinstance(captions, str):
                captions = ast.literal_eval(captions)

            cap_id = random.randrange(len(captions))
            caption = captions[cap_id]
            filename = row["filename"]
            img_id = int(row["img_id"])
            split = row["split"]
        else:
            row = self.samples[index]
            caption = row["caption"]
            filename = row["filename"]
            img_id = int(row["img_id"])
            split = row["split"]
            cap_id = row["cap_id"]

        image_path = os.path.join(self.image_root, filename)

        if not os.path.exists(image_path):
            raise FileNotFoundError(f"image not found: {image_path}")

        image = Image.open(image_path).convert("RGB")

        if self.image_transform is not None:
            image = self.image_transform(image)

        sample = {
            "image": image,
            "caption": caption,
            "img_id": img_id,
            "filename": filename,
            "split": split,
            "index": index,
            "image_path": image_path,
            "cap_id": cap_id,
        }
        return sample