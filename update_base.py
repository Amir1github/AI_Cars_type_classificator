import subprocess
import sys

PYTHON = sys.executable  # текущий python

print("=== Запуск обучения модели (train.py) ===")
subprocess.run([PYTHON, "train.py"], check=True)

print("=== Обучение завершено ===")
print("=== Запуск обновления базы (seen.py) ===")
subprocess.run([PYTHON, "seen.py"], check=True)
