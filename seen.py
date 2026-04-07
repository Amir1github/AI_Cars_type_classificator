import argparse
import logging
import os

import faiss
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models

from pipeline_common import (
    DEFAULT_MAX_PER_CLASS,
    build_transform,
    select_capped_files_by_class,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("indexing.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


DATA_DIR = "types"
IMG_SIZE = 224
NUM_CLASSES = 4
EMB_PATH = "embeddings.pt"
INDEX_PATH = "faiss.index"
PATHS_PATH = "image_paths.pt"
MODEL_PATH = "car_type_model.pth"


def choose_device(use_gpu: bool) -> torch.device:
    if use_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    if use_gpu and not torch.cuda.is_available():
        logger.warning("GPU requested, but CUDA is unavailable. Falling back to CPU.")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true", help="Index on CUDA GPU if available")
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=DEFAULT_MAX_PER_CLASS,
        help="Max images per class for indexing",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    args = parser.parse_args()

    if not os.path.exists(DATA_DIR):
        logger.error(f"Directory not found: {DATA_DIR}")
        raise SystemExit(1)

    transform = build_transform(IMG_SIZE, train_mode=False)
    device = choose_device(args.gpu)
    logger.info(f"Device: {device}")

    logger.info("Loading finetuned MobileNet_V2...")
    try:
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(model.last_channel, NUM_CLASSES)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.to(device)
        model.eval()
    except Exception as e:
        logger.error(f"Model load error: {e}")
        raise SystemExit(1)

    selection = select_capped_files_by_class(DATA_DIR, max_per_class=args.max_per_class, seed=args.seed)
    logger.info(f"Max per class: {selection.max_per_class}")
    for cls in sorted(selection.total_images_per_class):
        logger.info(
            f"Class '{cls}': images {selection.selected_images_per_class[cls]} of {selection.total_images_per_class[cls]}, "
            f"unique objects {selection.selected_unique_per_class[cls]} of {selection.total_unique_per_class[cls]}"
        )

    selected_files = selection.selected_files
    logger.info(f"Total selected images: {len(selected_files)}")

    embeddings = []
    image_paths = []
    logger.info("Extracting embeddings...")

    with torch.no_grad():
        for img_path in selected_files:
            try:
                img = Image.open(img_path).convert("RGB")
                img = transform(img).unsqueeze(0).to(device)
                features = model.features(img)
                features = F.adaptive_avg_pool2d(features, (1, 1)).reshape(features.size(0), -1)
                embeddings.append(features.squeeze(0).cpu())
                image_paths.append(img_path)
            except Exception as e:
                logger.warning(f"Skip file {img_path}: {e}")

    if not embeddings:
        logger.error("No embeddings extracted.")
        raise SystemExit(1)

    embeddings = torch.stack(embeddings).to(torch.float32).contiguous()
    logger.info(f"Extracted: {embeddings.shape[0]} embeddings")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    emb_np = embeddings.numpy()
    faiss.normalize_L2(emb_np)
    index.add(emb_np)

    try:
        faiss.write_index(index, INDEX_PATH)
        torch.save(embeddings, EMB_PATH)
        torch.save(image_paths, PATHS_PATH)
        logger.info(f"Saved: {INDEX_PATH}, {EMB_PATH}, {PATHS_PATH}")
    except Exception as e:
        logger.error(f"Save error: {e}")
        raise SystemExit(1)

    logger.info("Indexing complete.")


if __name__ == "__main__":
    main()
