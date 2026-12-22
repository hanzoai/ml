#!/usr/bin/env python3
"""Дедупликация и разбиение датасета для обучения.

Читает JSONL файл с полями input/output, удаляет дубликаты по input,
разбивает на train/val/test по заданным пропорциям.

Usage:
    python3 scripts/deduplicate.py --input data.jsonl --output-dir data_split/
    python3 scripts/deduplicate.py --input data.jsonl --output-dir data_split/ --val-ratio 0.1 --test-ratio 0.1
"""
import argparse
import hashlib
import json
import os
import random
import sys


def load_jsonl(path):
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "input" in obj and "output" in obj:
                    samples.append(obj)
            except json.JSONDecodeError:
                continue
    return samples


def dedupe(samples):
    seen = set()
    unique = []
    for s in samples:
        key = hashlib.sha256(s["input"].encode("utf-8")).hexdigest()
        if key not in seen:
            seen.add(key)
            unique.append(s)
    return unique


def split(samples, val_ratio, test_ratio, seed=42):
    random.seed(seed)
    random.shuffle(samples)
    n = len(samples)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    test = samples[:n_test]
    val = samples[n_test : n_test + n_val]
    train = samples[n_test + n_val :]
    return train, val, test


def write_jsonl(samples, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Дедупликация и разбиение JSONL датасета")
    ap.add_argument("--input", required=True, help="Входной JSONL файл")
    ap.add_argument("--output-dir", required=True, help="Директория для результатов")
    ap.add_argument("--val-ratio", type=float, default=0.1, help="Доля валидации (0.0-1.0)")
    ap.add_argument("--test-ratio", type=float, default=0.1, help="Доля теста (0.0-1.0)")
    ap.add_argument("--seed", type=int, default=42, help="Seed для перемешивания")
    args = ap.parse_args()

    samples = load_jsonl(args.input)
    print(f"Загружено образцов: {len(samples)}")

    unique = dedupe(samples)
    print(f"После дедупликации: {len(unique)} (убрано дублей: {len(samples) - len(unique)})")

    train, val, test = split(unique, args.val_ratio, args.test_ratio, args.seed)
    print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")

    write_jsonl(train, os.path.join(args.output_dir, "train.jsonl"))
    write_jsonl(val, os.path.join(args.output_dir, "val.jsonl"))
    write_jsonl(test, os.path.join(args.output_dir, "test.jsonl"))
    print(f"Готово. Файлы в {args.output_dir}/")


if __name__ == "__main__":
    main()
