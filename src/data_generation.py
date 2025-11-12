import os
import numpy as np
from PIL import Image
import math
import random
import cv2

# --- Fault generation helpers (mirror paper descriptions) ---

def inject_drift(signal, max_amp=3.0, start_range=(10,50)):
    s = signal.copy().astype(float)
    n = len(s)
    start = random.randint(*start_range)
    b0 = max_amp / (n - start + 1)
    for i in range(start, n):
        s[i] += (i - start + 1) * b0
    return s

def inject_bias(signal, bias_val=3.0, instances=3, inst_len=10, start_range=(10,50)):
    s = signal.copy().astype(float)
    n = len(s)
    for _ in range(instances):
        start = random.randint(*start_range)
        end = min(n, start + inst_len)
        s[start:end] += bias_val
    return s

def inject_stuck(signal, add_bias=5.0):
    s = signal.copy().astype(float)
    n = len(s)
    stuck_val = random.uniform(np.min(signal), np.max(signal)) + add_bias
    # choose random span to be stuck or full stuck -> here simulate temporary by a block
    if random.random() < 0.5:
        start = random.randint(0, n-10)
        end = min(n, start + random.randint(5, 30))
        s[start:end] = stuck_val
    else:
        s[:] = stuck_val
    return s

def inject_spike(signal, spike_amp=3.0):
    s = signal.copy().astype(float)
    n = len(s)
    freq = random.randint(2, 8)
    for v in range(1, n//freq + 1):
        idx = v * freq
        if idx < n:
            s[idx: idx+2] += spike_amp   # spike lasts 2 time points
    return s

def inject_erratic(signal, var_scale=3.0):
    s = signal.copy().astype(float)
    noise = np.random.normal(0, np.std(signal)*var_scale, size=s.shape)
    # keep deviations small as paper suggests: scale var_scale carefully (e.g., 0.1-0.5)
    # We'll choose var_scale small
    s += noise * 0.1
    return s

def inject_data_loss(signal, loss_ratio=0.1):
    s = signal.copy().astype(float)
    n = len(s)
    block_size = random.choice([5, 10, 15])
    target_losses = int(n * loss_ratio)
    removed = 0
    while removed < target_losses:
        start = random.randint(0, n-1)
        end = min(n, start + block_size)
        s[start:end] = 0.0  # replaced with near zero
        removed += (end - start)
    return s

# --- GAF conversion (summarized from paper) ---
def time_series_to_gaf(x):
    """
    x: 1D numpy array
    returns: 2D numpy array (GAF)
    """
    x = np.array(x).astype(float)
    # rescale to [-1,1]
    minx, maxx = np.min(x), np.max(x)
    if maxx - minx == 0:
        x_ = np.zeros_like(x)
    else:
        x_ = 2 * (x - minx) / (maxx - minx) - 1
    # numerical stability
    x_ = np.clip(x_, -1, 1)
    phi = np.arccos(x_)   # angles in [0, pi]
    # G = cos(phi_i + phi_j)
    G = np.cos(np.add.outer(phi, phi))
    # normalize to [0,255] for image save
    G_norm = (G - G.min()) / (G.max() - G.min() + 1e-12)
    G_img = (G_norm * 255).astype(np.uint8)
    return G_img

# Example: create dataset from base normal series
def generate_faulty_dataset(base_signals, out_dir, samples_per_class=550, seq_len=64):
    """
    base_signals: list/array of normal sequences (1D)
    out_dir: folder to store folders per class with GAF images
    """
    os.makedirs(out_dir, exist_ok=True)
    classes = {
        'normal': lambda s: s,
        'drift': inject_drift,
        'bias': inject_bias,
        'stuck': inject_stuck,
        'spike': inject_spike,
        'erratic': inject_erratic,
        'data_loss': inject_data_loss
    }
    for cls in classes:
        os.makedirs(os.path.join(out_dir, cls), exist_ok=True)

    for cls, fn in classes.items():
        for i in range(samples_per_class):
            base = random.choice(base_signals)
            # optionally add small gaussian noise to simulate measurement noise
            base_noisy = base + np.random.normal(0, 0.01, size=base.shape)
            if cls == 'normal':
                s = base_noisy.copy()
            else:
                s = fn(base_noisy)
            # ensure length seq_len (trunc/pad)
            if len(s) > seq_len:
                start = random.randint(0, len(s)-seq_len)
                s = s[start: start+seq_len]
            elif len(s) < seq_len:
                s = np.pad(s, (0, seq_len-len(s)), 'edge')
            # convert to GAF and save
            G = time_series_to_gaf(s)
            img = Image.fromarray(G)
            img.save(os.path.join(out_dir, cls, f"{cls}_{i:04d}.png"))
