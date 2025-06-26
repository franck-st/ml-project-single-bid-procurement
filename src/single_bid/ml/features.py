"""feature maps"""

import numpy as np


def polynomial(z, degree):
    """z, z², ... z^degree"""
    # a duration 100 std away, cubed, made the gradient descent crawl
    z = np.clip(z, -3, 3)
    return np.column_stack([z ** d for d in range(1, degree + 1)])


def cross(a, b):
    """cross of two columns"""
    return np.array([f"{x}|{y}" for x, y in zip(a, b)], dtype=object)
