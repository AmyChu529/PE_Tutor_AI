import numpy as np


def calc_angle(a, b, c):
    """
    計算三個關節點形成的角度
    a, b, c 都是 (x, y) 座標
    b 是頂點（中間那個關節）
    """
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba)
                                  * np.linalg.norm(bc) + 1e-6)
    angle = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
    return round(angle)


def get_coords(landmarks, idx, w, h):
    """從 landmarks 取出第 idx 個關節的螢幕座標"""
    lm = landmarks[idx]
    return (lm.x * w, lm.y * h)
