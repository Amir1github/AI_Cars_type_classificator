import argparse
import csv
import os
from datetime import datetime
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
import faiss
from torchvision import models
from PIL import Image, ImageEnhance, ImageStat
from flask import Flask, request, jsonify
from flask_cors import CORS

from pipeline_common import build_transform

# ===== ЛОГГИНГ ТЕСТИРОВАНИЯ =====
TEST_LOG_PATH = "prediction_test_log.csv"
LOG_HEADERS = [
    "timestamp", "image_path", "real_category", "predicted_category",
    "confidence_pct", "similarity", "top2_similarity", "margin",
    "vote_class", "vote_ratio", "correct", "status"
]

# ===== CONFIG =====
IMG_SIZE = 224
NUM_CLASSES = 4
THRESHOLD = 0.82
MARGIN_THRESHOLD = 0.02
CONFIDENCE_THRESHOLD = 38.0
KNN_K = 5
MAX_FILES = 4
DARK_LUMA_THRESHOLD = 70.0

MODEL_PATH = "car_type_model.pth"
INDEX_PATH = "faiss.index"
PATHS_PATH = "image_paths.pt"
CLASS_NAMES = ["1type", "2type", "3type", "4type"]

# ===== TRANSFORM =====
transform = build_transform(IMG_SIZE, train_mode=False)

# ===== MODEL =====
model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Linear(model.last_channel, NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

# ===== FAISS =====
index = faiss.read_index(INDEX_PATH)
index_paths = torch.load(PATHS_PATH, map_location="cpu")


def get_class_from_path(path: str) -> str:
    cls = os.path.basename(os.path.dirname(os.path.normpath(path)))
    return cls if cls in CLASS_NAMES else "unknown"


index_labels = [get_class_from_path(p) for p in index_paths]

def preprocess_image(img: Image.Image):
    img = img.convert("RGB")
    gray = img.convert("L")
    mean_luma = ImageStat.Stat(gray).mean[0]
    brightened = False

    if mean_luma < DARK_LUMA_THRESHOLD:
        # Adaptive brighten for underexposed photos.
        factor = max(1.15, min(2.2, 120.0 / max(mean_luma, 1.0)))
        img = ImageEnhance.Brightness(img).enhance(factor)
        img = ImageEnhance.Contrast(img).enhance(1.08)
        brightened = True

    return transform(img).unsqueeze(0), mean_luma, brightened

def extract_features(img_tensor):
    features = model.features(img_tensor)
    features = F.adaptive_avg_pool2d(features, (1, 1)).reshape(features.size(0), -1)
    return features


def check_seen(features):
    if index.ntotal == 0:
        return {
            "top1_similarity": -1.0,
            "top2_similarity": -1.0,
            "margin": -1.0,
            "neighbor_labels": [],
            "vote_label": "unknown",
            "vote_ratio": 0.0,
        }

    emb = features.detach().cpu().to(torch.float32).numpy()
    faiss.normalize_L2(emb)
    k = min(KNN_K, index.ntotal)
    scores, ids = index.search(emb, k)
    score_row = scores[0].tolist()
    id_row = ids[0].tolist()

    top1_similarity = float(score_row[0]) if score_row else -1.0
    top2_similarity = float(score_row[1]) if len(score_row) > 1 else -1.0
    margin = top1_similarity - top2_similarity if top2_similarity >= 0 else top1_similarity

    neighbor_labels = []
    for idx in id_row:
        if 0 <= idx < len(index_labels):
            neighbor_labels.append(index_labels[idx])
        else:
            neighbor_labels.append("unknown")

    label_counts = Counter(neighbor_labels)
    voted_label, voted_count = label_counts.most_common(1)[0]
    vote_ratio = voted_count / max(len(neighbor_labels), 1)

    return {
        "top1_similarity": top1_similarity,
        "top2_similarity": top2_similarity,
        "margin": margin,
        "neighbor_labels": neighbor_labels,
        "vote_label": voted_label,
        "vote_ratio": vote_ratio,
    }

def predict_one(img: Image.Image):
    img_tensor, mean_luma, brightened = preprocess_image(img)
    with torch.no_grad():
        features = extract_features(img_tensor)
    nn_info = check_seen(features)
    similarity = nn_info["top1_similarity"]
    vote_class = nn_info["vote_label"]

    result = {
        "status": (
            "manual_review"
            if (similarity < THRESHOLD or nn_info["margin"] < MARGIN_THRESHOLD)
            else "ok"
        ),
        "similarity": round(float(similarity), 3),
        "top2_similarity": round(float(nn_info["top2_similarity"]), 3),
        "margin": round(float(nn_info["margin"]), 3),
        "vote_class": vote_class,
        "vote_ratio": round(float(nn_info["vote_ratio"]), 3),
        "knn_labels": nn_info["neighbor_labels"],
        "mean_luminance": round(float(mean_luma), 2),
        "brightened": brightened,
    }

    if result["status"] == "manual_review":
        return result

    with torch.no_grad():
        out = model.classifier(features)
        probs = torch.softmax(out, 1)
        if vote_class in CLASS_NAMES:
            pred_idx = CLASS_NAMES.index(vote_class)
            conf = probs[0, pred_idx]
        else:
            conf, pred = torch.max(probs, 1)
            pred_idx = pred.item()

    confidence_pct = round(conf.item() * 100, 2)
    if confidence_pct < CONFIDENCE_THRESHOLD:
        result["status"] = "manual_review"
        result["confidence"] = confidence_pct
        return result

    result.update({
        "class_id": pred_idx,
        "class_name": CLASS_NAMES[pred_idx],
        "confidence": confidence_pct,
    })
    return result

def aggregate_predictions(results):
    ok_results = [r for r in results if r["status"] == "ok"]
    if not ok_results:
        return {
            "status": "manual_review",
            "message": "Все изображения отправлены на ручную проверку",
        }

    class_scores = {}
    for r in ok_results:
        cls = r["class_name"]
        score = (r["confidence"] / 100.0) * max(r["similarity"], 0.0)
        class_scores[cls] = class_scores.get(cls, 0.0) + score

    final_class = max(class_scores, key=class_scores.get)
    class_samples = [r for r in ok_results if r["class_name"] == final_class]
    avg_conf = sum(r["confidence"] for r in class_samples) / len(class_samples)
    avg_similarity = sum(r["similarity"] for r in class_samples) / len(class_samples)

    return {
        "status": "ok",
        "class_id": CLASS_NAMES.index(final_class),
        "class_name": final_class,
        "confidence": round(avg_conf, 2),
        "similarity": round(avg_similarity, 3),
        "voted_by": len(class_samples),
        "ok_images": len(ok_results),
    }

# ===== WEB =====
app = Flask(__name__)
CORS(app)

@app.route("/predict", methods=["POST"])
def predict():
    files = []
    if "images" in request.files:
        files.extend(request.files.getlist("images"))
    if "image" in request.files:
        files.append(request.files["image"])

    files = [f for f in files if f and f.filename]
    if not files:
        return jsonify({"error": "no image"}), 400
    if len(files) > MAX_FILES:
        return jsonify({"error": f"max {MAX_FILES} images"}), 400

    results = []
    for idx, file_obj in enumerate(files, start=1):
        img = Image.open(file_obj).convert("RGB")
        one = predict_one(img)
        one["image_index"] = idx
        one["filename"] = file_obj.filename
        results.append(one)

    aggregate = aggregate_predictions(results)
    aggregate["images"] = results
    aggregate["analyzed_images"] = len(results)
    aggregate["brightened_images"] = sum(1 for r in results if r["brightened"])

    return jsonify(aggregate)


@app.route("/log_test", methods=["POST"])
def log_test():
    data = request.get_json()
    if not data or "real_category" not in data:
        return jsonify({"error": "real_category required"}), 400

    real_raw = str(data["real_category"]).strip()
    if not real_raw:
        return jsonify({"error": "real_category empty"}), 400

    real_category = real_raw
    if real_raw.isdigit() and 0 <= int(real_raw) < len(CLASS_NAMES):
        real_category = CLASS_NAMES[int(real_raw)]

    pred_category = data.get("predicted_category", "manual_review")
    conf = float(data.get("confidence_pct", 0))
    sim = float(data.get("similarity", 0))
    status = data.get("status", "ok")
    filenames = data.get("filenames", [])
    image_path = "; ".join(filenames) if filenames else "web_upload"
    correct = "1" if pred_category == real_category else "0"

    row = {
        "timestamp": datetime.now().isoformat(),
        "image_path": image_path,
        "real_category": real_category,
        "predicted_category": pred_category,
        "confidence_pct": conf,
        "similarity": sim,
        "top2_similarity": float(data.get("top2_similarity", 0.0)),
        "margin": float(data.get("margin", 0.0)),
        "vote_class": data.get("vote_class", ""),
        "vote_ratio": float(data.get("vote_ratio", 0.0)),
        "correct": correct,
        "status": status,
    }
    append_test_log(row)
    return jsonify({"ok": True, "message": f"Записано в {TEST_LOG_PATH}"})


# ===== РЕЖИМ ТЕСТИРОВАНИЯ (КОНСОЛЬ) =====
def init_test_log():
    if os.path.exists(TEST_LOG_PATH):
        with open(TEST_LOG_PATH, "r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter=";")
            current_headers = next(reader, [])
        if current_headers == LOG_HEADERS:
            return

        backup_path = f"{TEST_LOG_PATH}.bak.{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        os.replace(TEST_LOG_PATH, backup_path)
        print(f"  WARNING: old log format was backed up to {backup_path}")

    with open(TEST_LOG_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(LOG_HEADERS)


def append_test_log(row: dict):
    init_test_log()
    with open(TEST_LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow([row.get(h, "") for h in LOG_HEADERS])


def infer_real_category_from_path(path: str, default_real_category: str = "unknown") -> str:
    parent = os.path.basename(os.path.dirname(os.path.normpath(path)))
    if parent in CLASS_NAMES:
        return parent
    return default_real_category


def run_batch_mode(batch_dir: str, default_real_category: str = "unknown"):
    init_test_log()
    if not os.path.isdir(batch_dir):
        print(f"Папка не найдена: {batch_dir}")
        return

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_paths = []
    for root, _, files in os.walk(batch_dir):
        for name in files:
            ext = os.path.splitext(name)[1].lower()
            if ext in exts:
                image_paths.append(os.path.join(root, name))
    image_paths.sort()

    if not image_paths:
        print(f"В папке нет изображений: {batch_dir}")
        return

    total = 0
    ok = 0
    manual = 0
    for path in image_paths:
        total += 1
        try:
            img = Image.open(path).convert("RGB")
            result = predict_one(img)
        except Exception as e:
            print(f"[{total}] Ошибка чтения {path}: {e}")
            continue

        real_category = infer_real_category_from_path(path, default_real_category)
        pred_category = result.get("class_name", "manual_review") if result["status"] == "ok" else "manual_review"
        conf = result.get("confidence", 0.0) if result["status"] == "ok" else 0.0
        sim = result.get("similarity", 0.0)
        top2 = result.get("top2_similarity", 0.0)
        margin = result.get("margin", 0.0)
        vote_class = result.get("vote_class", "")
        vote_ratio = result.get("vote_ratio", 0.0)
        if real_category == "unknown":
            correct = ""
        else:
            correct = "1" if pred_category == real_category else "0"

        row = {
            "timestamp": datetime.now().isoformat(),
            "image_path": os.path.abspath(path),
            "real_category": real_category,
            "predicted_category": pred_category,
            "confidence_pct": conf,
            "similarity": sim,
            "top2_similarity": top2,
            "margin": margin,
            "vote_class": vote_class,
            "vote_ratio": vote_ratio,
            "correct": correct,
            "status": result["status"],
        }
        append_test_log(row)

        if result["status"] == "ok":
            ok += 1
        else:
            manual += 1

        print(f"[{total}/{len(image_paths)}] {os.path.basename(path)} -> {pred_category} ({result['status']})")

    print("\n=== Batch completed ===")
    print(f"Images: {total}")
    print(f"OK: {ok}")
    print(f"Manual review: {manual}")
    print(f"Log: {TEST_LOG_PATH}")


def run_test_mode():
    init_test_log()
    print("\n=== Режим тестирования модели ===\n")
    print(f"Доступные категории: {CLASS_NAMES}")
    print("(введите номер 0-3 или имя категории, например: 1type)\n")

    while True:
        path = input("Путь к изображению (или Enter для выхода): ").strip()
        if not path:
            break
        if not os.path.isfile(path):
            print(f"  ⚠ Файл не найден: {path}\n")
            continue

        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            print(f"  ⚠ Ошибка загрузки: {e}\n")
            continue

        result = predict_one(img)

        print("\n--- Результат модели ---")
        print(f"  Статус: {result['status']}")
        print(f"  Similarity top1: {result.get('similarity', '-')}")
        print(f"  Similarity top2: {result.get('top2_similarity', '-')}")
        print(f"  Margin: {result.get('margin', '-')}")
        print(f"  kNN vote: {result.get('vote_class', '-')} ({result.get('vote_ratio', '-')})")
        if result["status"] == "ok":
            print(f"  Предсказание: {result['class_name']}")
            print(f"  Вероятность: {result['confidence']}%")
        print()

        real_raw = input("Введите РЕАЛЬНУЮ категорию машины: ").strip()
        if not real_raw:
            print("  Пропущено (не записано в лог)\n")
            continue

        real_category = real_raw
        if real_raw.isdigit() and 0 <= int(real_raw) < len(CLASS_NAMES):
            real_category = CLASS_NAMES[int(real_raw)]

        pred_category = result.get("class_name", "-") if result["status"] == "ok" else "manual_review"
        conf = result.get("confidence", 0.0) if result["status"] == "ok" else 0.0
        sim = result.get("similarity", 0.0)
        correct = "1" if pred_category == real_category else "0"

        row = {
            "timestamp": datetime.now().isoformat(),
            "image_path": os.path.abspath(path),
            "real_category": real_category,
            "predicted_category": pred_category,
            "confidence_pct": conf,
            "similarity": sim,
            "top2_similarity": result.get("top2_similarity", 0.0),
            "margin": result.get("margin", 0.0),
            "vote_class": result.get("vote_class", ""),
            "vote_ratio": result.get("vote_ratio", 0.0),
            "correct": correct,
            "status": result["status"],
        }
        append_test_log(row)
        print(f"  ✓ Записано в {TEST_LOG_PATH}\n")


# ===== MAIN =====
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--web", action="store_true", help="Запуск веб-сервера")
    parser.add_argument("--test", action="store_true", help="Режим тестирования: запрос картинки, ввод реальной категории, лог в CSV")
    parser.add_argument("--batch-dir", type=str, help="Папка с изображениями для пакетного прогона и записи в лог")
    parser.add_argument("--batch-real", type=str, default="unknown", help="Реальная категория для batch, если не определяется из имени папки")
    args = parser.parse_args()

    if args.test:
        run_test_mode()
    elif args.batch_dir:
        run_batch_mode(args.batch_dir, args.batch_real)
    elif args.web:
        app.run(debug=True)
    else:
        parser.print_help()
