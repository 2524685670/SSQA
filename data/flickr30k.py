import os
import glob
import random
from typing import List

from PIL import Image
from torch.utils.data import Dataset
from transformers import CLIPProcessor

class Flickr30KDataset(Dataset):
    def __init__(
        self,
        images_dir: str,
        sentences_dir: str,
        split: str = "train",
        max_samples: int = None,
        captions_per_image: int = 5,
        shuffle: bool = True,
    ):
        super().__init__()
        self.images_dir = images_dir
        self.sentences_dir = sentences_dir
        self.captions_per_image = captions_per_image

        image_paths = sorted(
            glob.glob(os.path.join(images_dir, "*.jpg")) +
            glob.glob(os.path.join(images_dir, "*.png")) +
            glob.glob(os.path.join(images_dir, "*.jpeg"))
        )

        pairs = []

        for img_path in image_paths:
            image_id = os.path.splitext(os.path.basename(img_path))[0]
            sent_path = os.path.join(sentences_dir, image_id + ".txt")

            if not os.path.exists(sent_path):
                continue

            captions = self._read_captions(sent_path)
            if len(captions) == 0:
                continue

            captions = captions[:captions_per_image]

            for cap in captions:
                pairs.append((img_path, cap))

        if shuffle:
            random.shuffle(pairs)

        if max_samples is not None:
            pairs = pairs[:max_samples]

        self.pairs = pairs

        print(f"[Dataset] Loaded {len(self.pairs)} image-text pairs.")

    def _read_captions(self, path: str) -> List[str]:
        captions = []
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()
            if len(line) == 0:
                continue

            if "\t" in line:
                line = line.split("\t")[-1].strip()

            captions.append(line)

        return captions

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, caption = self.pairs[idx]
        image = Image.open(img_path).convert("RGB")
        return {
            "image": image,
            "text": caption,
            "image_path": img_path,
            "sample_id": f"{os.path.abspath(img_path)}\t{caption}",
        }

class Flickr30KRetrievalEvalDataset:
    def __init__(
        self,
        images_dir: str,
        sentences_dir: str,
        max_images: int = None,
        captions_per_image: int = 5,
    ):
        self.images_dir = images_dir
        self.sentences_dir = sentences_dir
        self.captions_per_image = captions_per_image

        image_paths = sorted(
            glob.glob(os.path.join(images_dir, "*.jpg")) +
            glob.glob(os.path.join(images_dir, "*.png")) +
            glob.glob(os.path.join(images_dir, "*.jpeg"))
        )

        if max_images is not None:
            image_paths = image_paths[:max_images]

        self.images = []
        self.captions = []
        self.image_to_text_gt = []
        self.text_to_image_gt = []

        caption_idx = 0

        for img_path in image_paths:
            image_id = os.path.splitext(os.path.basename(img_path))[0]
            sent_path = os.path.join(sentences_dir, image_id + ".txt")

            if not os.path.exists(sent_path):
                continue

            captions = self._read_captions(sent_path)
            if len(captions) == 0:
                continue

            captions = captions[:captions_per_image]

            self.images.append(img_path)

            gt_caption_ids = []
            for cap in captions:
                self.captions.append(cap)
                self.text_to_image_gt.append(len(self.images) - 1)
                gt_caption_ids.append(caption_idx)
                caption_idx += 1

            self.image_to_text_gt.append(gt_caption_ids)

        print(f"[EvalDataset] #Images={len(self.images)}, #Captions={len(self.captions)}")

    def _read_captions(self, path: str) -> List[str]:
        captions = []
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()
            if len(line) == 0:
                continue

            if "\t" in line:
                line = line.split("\t")[-1].strip()

            captions.append(line)

        return captions

def collate_fn(batch, processor: CLIPProcessor):
    images = [x["image"] for x in batch]
    texts = [x["text"] for x in batch]

    inputs = processor(
        text=texts,
        images=images,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77,
    )

    return inputs