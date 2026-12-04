from __future__ import annotations

import glob
import os
import random
import re
from collections import defaultdict
from typing import List, Optional

from PIL import Image
from torch.utils.data import Dataset
from transformers import CLIPProcessor

SAMPLE_KEY_SCHEMA = "flickr30k-image-caption-ordinal-v1"
# Recorded in checkpoints/manifests so features from the old markup-bearing
# captions cannot be mistaken for features from cleaned captions.
CAPTION_PREPROCESSING = "flickr30k_entities_markup_stripped_v1"

# Flickr30k-Entities wraps phrases as "[/EN#<id>/<type>[/<type>...] <words>]".
# Only the words are caption text; entity ids/types are annotations.
_ENTITY_MARKUP = re.compile(r"\[/EN#\d+(?:/[^\s\[\]]+)+\s+([^\[\]]*)\]")


def strip_entity_markup(caption: str) -> str:
    return _ENTITY_MARKUP.sub(r"\1", caption)


def normalize_caption(caption: str) -> str:
    return " ".join(strip_entity_markup(caption).strip().split())


def stable_sample_key(image_id: str, caption_ordinal: int) -> str:
    if caption_ordinal < 0:
        raise ValueError("caption_ordinal must be non-negative")
    return f"flickr30k/{image_id}/caption/{caption_ordinal}"


def _image_paths(images_dir: str) -> List[str]:
    return sorted(
        glob.glob(os.path.join(images_dir, "*.jpg"))
        + glob.glob(os.path.join(images_dir, "*.png"))
        + glob.glob(os.path.join(images_dir, "*.jpeg"))
    )


def _read_captions(path: str) -> List[str]:
    captions = []
    with open(path, "r", encoding="utf-8", errors="ignore") as stream:
        for raw_line in stream:
            line = raw_line.strip()
            if not line:
                continue
            if "\t" in line:
                line = line.split("\t")[-1]
            caption = normalize_caption(line)
            if caption:
                captions.append(caption)
    return captions


def read_split_ids(split_file: str) -> set[str]:
    with open(split_file, "r", encoding="utf-8") as stream:
        return {
            os.path.splitext(os.path.basename(line.strip()))[0]
            for line in stream
            if line.strip()
        }


def validate_disjoint_splits(**named_split_files: str) -> None:
    """Fail fast when any two configured image-id splits overlap."""
    split_ids = {
        name: read_split_ids(path) for name, path in named_split_files.items()
    }
    names = list(split_ids)
    for left_idx, left_name in enumerate(names):
        for right_name in names[left_idx + 1 :]:
            overlap = split_ids[left_name] & split_ids[right_name]
            if overlap:
                examples = ", ".join(sorted(overlap)[:5])
                raise ValueError(
                    f"splits {left_name!r} and {right_name!r} overlap on "
                    f"{len(overlap)} image ids (examples: {examples})"
                )


class Flickr30KDataset(Dataset):
    def __init__(
        self,
        images_dir: str,
        sentences_dir: str,
        split: str = "train",
        max_samples: Optional[int] = None,
        captions_per_image: int = 5,
        shuffle: bool = True,
        seed: int = 0,
        split_file: Optional[str] = None,
        shuffle_by_image: bool = False,
    ) -> None:
        super().__init__()
        if captions_per_image <= 0:
            raise ValueError("captions_per_image must be positive")
        self.images_dir = os.path.abspath(images_dir)
        self.sentences_dir = os.path.abspath(sentences_dir)
        self.split = split
        self.captions_per_image = captions_per_image
        self.split_file = os.path.abspath(split_file) if split_file else None
        allowed_ids = read_split_ids(self.split_file) if self.split_file else None

        pairs = []
        for image_path in _image_paths(self.images_dir):
            image_id = os.path.splitext(os.path.basename(image_path))[0]
            if allowed_ids is not None and image_id not in allowed_ids:
                continue
            sentence_path = os.path.join(self.sentences_dir, image_id + ".txt")
            if not os.path.isfile(sentence_path):
                continue
            for ordinal, caption in enumerate(_read_captions(sentence_path)[:captions_per_image]):
                pairs.append((image_path, image_id, ordinal, caption))

        if shuffle:
            rng = random.Random(seed)
            if shuffle_by_image:
                grouped = defaultdict(list)
                for pair in pairs:
                    grouped[pair[1]].append(pair)
                image_ids = list(grouped)
                rng.shuffle(image_ids)
                pairs = [pair for image_id in image_ids for pair in grouped[image_id]]
            else:
                rng.shuffle(pairs)
        if max_samples is not None:
            if max_samples < 0:
                raise ValueError("max_samples must be non-negative")
            pairs = pairs[:max_samples]
        self.pairs = pairs
        self.sample_ids = [stable_sample_key(image_id, ordinal) for _, image_id, ordinal, _ in pairs]
        if len(self.sample_ids) != len(set(self.sample_ids)):
            raise ValueError("Flickr30K sample keys are not unique")
        print(f"[Dataset] Loaded {len(self.pairs)} image-text pairs.")

    @staticmethod
    def _read_captions(path: str) -> List[str]:
        return _read_captions(path)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        image_path, image_id, caption_ordinal, caption = self.pairs[idx]
        with Image.open(image_path) as image:
            rgb_image = image.convert("RGB")
        return {
            "image": rgb_image,
            "text": caption,
            "image_path": image_path,
            "image_id": image_id,
            "caption_ordinal": caption_ordinal,
            "positive_group": image_id,
            "sample_id": stable_sample_key(image_id, caption_ordinal),
        }


class Flickr30KRetrievalEvalDataset:
    def __init__(
        self,
        images_dir: str,
        sentences_dir: str,
        max_images: Optional[int] = None,
        captions_per_image: int = 5,
    ) -> None:
        self.images_dir = os.path.abspath(images_dir)
        self.sentences_dir = os.path.abspath(sentences_dir)
        self.captions_per_image = captions_per_image
        image_paths = _image_paths(self.images_dir)
        if max_images is not None:
            image_paths = image_paths[:max_images]

        self.images = []
        self.image_ids = []
        self.captions = []
        self.caption_ids = []
        self.image_to_text_gt = []
        self.text_to_image_gt = []
        caption_idx = 0
        for image_path in image_paths:
            image_id = os.path.splitext(os.path.basename(image_path))[0]
            sentence_path = os.path.join(self.sentences_dir, image_id + ".txt")
            if not os.path.isfile(sentence_path):
                continue
            captions = _read_captions(sentence_path)[:captions_per_image]
            if not captions:
                continue
            self.images.append(image_path)
            self.image_ids.append(image_id)
            ground_truth = []
            for ordinal, caption in enumerate(captions):
                self.captions.append(caption)
                self.caption_ids.append(stable_sample_key(image_id, ordinal))
                self.text_to_image_gt.append(len(self.images) - 1)
                ground_truth.append(caption_idx)
                caption_idx += 1
            self.image_to_text_gt.append(ground_truth)
        print(f"[EvalDataset] #Images={len(self.images)}, #Captions={len(self.captions)}")

    @staticmethod
    def _read_captions(path: str) -> List[str]:
        return _read_captions(path)


def collate_fn(batch, processor: CLIPProcessor, include_metadata: bool = False):
    encoded = processor(
        text=[item["text"] for item in batch],
        images=[item["image"] for item in batch],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77,
    )
    if include_metadata:
        encoded["positive_groups"] = [item["positive_group"] for item in batch]
        encoded["sample_ids"] = [item["sample_id"] for item in batch]
    return encoded
