#!/usr/bin/env python3
"""Smoke test градиентов на синтетических данных.

Проверяет, что forward/backward проход работают и градиенты ненулевые.
Не требует приватного датасета — использует синтетические тензоры.

Usage:
    python3 scripts/smoke_test_gradients.py
"""
import os
import sys

try:
    import numpy as np
except ImportError:
    print("numpy не установлен, устанавливаем...")
    os.system("pip install numpy -q")
    import numpy as np


def relu(x):
    return np.maximum(0, x)


def relu_derivative(x):
    return (x > 0).astype(float)


def forward_backward(X, y, W1, b1, W2, b2, lr=0.01):
    # Forward
    z1 = X @ W1 + b1
    a1 = relu(z1)
    z2 = a1 @ W2 + b2
    a2 = relu(z2)

    # Loss: MSE
    loss = np.mean((a2 - y) ** 2)

    # Backward
    d_a2 = 2 * (a2 - y) / y.size
    d_z2 = d_a2 * relu_derivative(z2)
    d_W2 = a1.T @ d_z2
    d_b2 = np.sum(d_z2, axis=0)
    d_a1 = d_z2 @ W2.T
    d_z1 = d_a1 * relu_derivative(z1)
    d_W1 = X.T @ d_z1
    d_b1 = np.sum(d_z1, axis=0)

    # Update
    W1 -= lr * d_W1
    b1 -= lr * d_b1
    W2 -= lr * d_W2
    b2 -= lr * d_b2

    return loss, d_W1, d_b1, d_W2, d_b2, W1, b1, W2, b2


def main():
    np.random.seed(42)

    # Синтетические данные: X (10x3), y (10x1)
    X = np.random.randn(10, 3)
    y = (X[:, 0] + X[:, 1] > 0).astype(float).reshape(-1, 1)

    # Инициализация весов
    W1 = np.random.randn(3, 4) * 0.1
    b1 = np.zeros(4)
    W2 = np.random.randn(4, 1) * 0.1
    b2 = np.zeros(1)

    losses = []
    for i in range(100):
        loss, d_W1, d_b1, d_W2, d_b2, W1, b1, W2, b2 = forward_backward(
            X, y, W1, b1, W2, b2, lr=0.1
        )
        losses.append(loss)

    # Проверки
    assert losses[-1] < losses[0], f"Loss не уменьшился: {losses[0]:.4f} -> {losses[-1]:.4f}"
    assert np.any(d_W1 != 0), "Градиенты W1 все нулевые"
    assert np.any(d_W2 != 0), "Градиенты W2 все нулевые"
    assert np.any(d_b1 != 0), "Градиенты b1 все нулевые"
    assert np.any(d_b2 != 0), "Градиенты b2 все нулевые"

    print(f"Loss: {losses[0]:.4f} -> {losses[-1]:.4f} (уменьшился на {(losses[0]-losses[-1])/losses[0]*100:.1f}%)")
    print(f"Градиенты: d_W1 any!=0={np.any(d_W1 != 0)}, d_W2 any!=0={np.any(d_W2 != 0)}")
    print("✅ Smoke test градиентов пройден")


if __name__ == "__main__":
    main()
