import os
import random
from collections import defaultdict
from dataclasses import dataclass

from PIL import Image
from torchvision import transforms


DEFAULT_MAX_PER_CLASS = 900


class ResizeWithPad:
    def __init__(self, size: int, fill: int = 0):
        self.size = size
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        scale = self.size / max(w, h)
        nw, nh = int(w * scale), int(h * scale)

        img = img.resize((nw, nh), Image.BILINEAR)
        new_img = Image.new("RGB", (self.size, self.size), (self.fill, self.fill, self.fill))
        pad_w = (self.size - nw) // 2
        pad_h = (self.size - nh) // 2
        new_img.paste(img, (pad_w, pad_h))
        return new_img


def build_transform(img_size: int, train_mode: bool = False):
    ops = [ResizeWithPad(img_size)]
    if train_mode:
        ops.extend([
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ])
    ops.append(transforms.ToTensor())
    return transforms.Compose(ops)


def extract_object_id(file_name: str) -> str:
    stem = os.path.splitext(file_name)[0]
    if "-" not in stem:
        return stem
    return stem.rsplit("-", 1)[0]


@dataclass
class BalancedSelection:
    selected_files: list[str]
    min_unique_objects: int
    selected_unique_per_class: dict[str, int]
    selected_images_per_class: dict[str, int]
    total_unique_per_class: dict[str, int]
    total_images_per_class: dict[str, int]


@dataclass
class CappedSelection:
    selected_files: list[str]
    max_per_class: int
    selected_unique_per_class: dict[str, int]
    selected_images_per_class: dict[str, int]
    total_unique_per_class: dict[str, int]
    total_images_per_class: dict[str, int]


def select_balanced_files_by_unique_objects(data_dir: str, seed: int = 42) -> BalancedSelection:
    rng = random.Random(seed)
    class_to_object_files: dict[str, dict[str, list[str]]] = {}
    total_unique_per_class: dict[str, int] = {}
    total_images_per_class: dict[str, int] = {}

    classes = sorted(
        cls for cls in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, cls))
    )
    if not classes:
        raise RuntimeError(f"No class directories found in '{data_dir}'")

    for cls in classes:
        cls_path = os.path.join(data_dir, cls)
        object_to_files: dict[str, list[str]] = defaultdict(list)

        for name in sorted(os.listdir(cls_path)):
            file_path = os.path.join(cls_path, name)
            if not os.path.isfile(file_path):
                continue
            object_id = extract_object_id(name)
            object_to_files[object_id].append(os.path.abspath(file_path))

        class_to_object_files[cls] = object_to_files
        total_unique_per_class[cls] = len(object_to_files)
        total_images_per_class[cls] = sum(len(v) for v in object_to_files.values())

    min_unique_objects = min(total_unique_per_class.values())
    selected_files: list[str] = []
    selected_unique_per_class: dict[str, int] = {}
    selected_images_per_class: dict[str, int] = {}

    for cls in classes:
        object_ids = list(class_to_object_files[cls].keys())
        rng.shuffle(object_ids)
        selected_ids = object_ids[:min_unique_objects]

        picked_images = []
        for object_id in selected_ids:
            picked_images.extend(class_to_object_files[cls][object_id])

        selected_files.extend(picked_images)
        selected_unique_per_class[cls] = len(selected_ids)
        selected_images_per_class[cls] = len(picked_images)

    return BalancedSelection(
        selected_files=selected_files,
        min_unique_objects=min_unique_objects,
        selected_unique_per_class=selected_unique_per_class,
        selected_images_per_class=selected_images_per_class,
        total_unique_per_class=total_unique_per_class,
        total_images_per_class=total_images_per_class,
    )


def select_capped_files_by_class(data_dir: str, max_per_class: int = 600, seed: int = 42) -> CappedSelection:
    rng = random.Random(seed)
    classes = sorted(
        cls for cls in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, cls))
    )
    if not classes:
        raise RuntimeError(f"No class directories found in '{data_dir}'")

    selected_files: list[str] = []
    selected_unique_per_class: dict[str, int] = {}
    selected_images_per_class: dict[str, int] = {}
    total_unique_per_class: dict[str, int] = {}
    total_images_per_class: dict[str, int] = {}

    for cls in classes:
        cls_path = os.path.join(data_dir, cls)
        object_to_files: dict[str, list[str]] = defaultdict(list)

        for name in sorted(os.listdir(cls_path)):
            file_path = os.path.join(cls_path, name)
            if not os.path.isfile(file_path):
                continue
            object_id = extract_object_id(name)
            object_to_files[object_id].append(os.path.abspath(file_path))

        for files in object_to_files.values():
            rng.shuffle(files)

        object_ids = list(object_to_files.keys())
        rng.shuffle(object_ids)
        total_unique_per_class[cls] = len(object_ids)
        total_images_per_class[cls] = sum(len(v) for v in object_to_files.values())

        # Round-robin sampling across objects to keep object diversity.
        selected_cls: list[str] = []
        pointers = {oid: 0 for oid in object_ids}
        while len(selected_cls) < max_per_class and object_ids:
            progressed = False
            for oid in object_ids:
                p = pointers[oid]
                files = object_to_files[oid]
                if p < len(files) and len(selected_cls) < max_per_class:
                    selected_cls.append(files[p])
                    pointers[oid] = p + 1
                    progressed = True
            if not progressed:
                break

        selected_files.extend(selected_cls)
        used_objects = {
            extract_object_id(os.path.basename(p))
            for p in selected_cls
        }
        selected_unique_per_class[cls] = len(used_objects)
        selected_images_per_class[cls] = len(selected_cls)

    return CappedSelection(
        selected_files=selected_files,
        max_per_class=max_per_class,
        selected_unique_per_class=selected_unique_per_class,
        selected_images_per_class=selected_images_per_class,
        total_unique_per_class=total_unique_per_class,
        total_images_per_class=total_images_per_class,
    )
