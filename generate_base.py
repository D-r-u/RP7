import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
from src.data_generation import generate_faulty_dataset

# Create 20 smooth sinusoidal "normal" sequences as base
base_signals = []
for _ in range(100):  # more diversity
    x = np.linspace(0, 2*np.pi, 128)
    func_type = np.random.choice(['sin', 'cos', 'triangle', 'sawtooth'])
    freq = np.random.uniform(0.5, 3.0)
    amp = np.random.uniform(0.8, 1.5)
    phase = np.random.uniform(0, np.pi)
    noise = np.random.normal(0, 0.1, len(x))

    if func_type == 'sin':
        y = amp * np.sin(freq * x + phase) + noise
    elif func_type == 'cos':
        y = amp * np.cos(freq * x + phase) + noise
    elif func_type == 'triangle':
        y = amp * (2/np.pi) * np.arcsin(np.sin(freq * x + phase)) + noise
    else:  # sawtooth
        y = amp * (2/np.pi) * np.arctan(np.tan(freq * x / 2 + phase)) + noise

    base_signals.append(y)


# Output directory for GAF dataset
out_dir = "data/gaf"
os.makedirs(out_dir, exist_ok=True)

# Generate dataset with all 6 fault types + normal
print("[+] Generating GAF dataset...")
generate_faulty_dataset(base_signals, out_dir=out_dir, samples_per_class=100, seq_len=64)
print("[✓] Dataset generation complete.")

# Print a quick summary of class folders and image counts
for cls in sorted(os.listdir(out_dir)):
    cls_path = os.path.join(out_dir, cls)
    if os.path.isdir(cls_path):
        count = len([f for f in os.listdir(cls_path) if f.endswith(".png")])
        print(f"  {cls:<10}: {count} images")

# Show one example GAF image to verify
sample_path = os.path.join(out_dir, "normal", "normal_0000.png")
if os.path.exists(sample_path):
    img = Image.open(sample_path)
    plt.imshow(img, cmap="gray")
    plt.title("Example GAF Image (Normal)")
    plt.axis("off")
    plt.show()
else:
    print("[!] Could not find example image to display.")
