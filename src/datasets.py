import os
from PIL import Image
from torchvision import transforms
import torch
from torch.utils.data import Dataset
from collections import defaultdict
import random

default_transform = transforms.Compose([
    transforms.Resize((224,224)),   # match ImageNet backbones
    transforms.Grayscale(num_output_channels=3),  # 3 channels for pretrained nets
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

class GAFImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root = root_dir
        self.transform = transform or default_transform
        self.samples = []  # list of (img_path, class_idx)
        self.class_to_idx = {}
        self.idx_to_class = {}
        self._build_index()

    def _build_index(self):
        classes = sorted(os.listdir(self.root))
        for i, cls in enumerate(classes):
            self.class_to_idx[cls] = i
            self.idx_to_class[i] = cls
            folder = os.path.join(self.root, cls)
            if not os.path.isdir(folder):
                continue
            for fn in os.listdir(folder):
                if fn.lower().endswith('.png'):
                    self.samples.append((os.path.join(folder, fn), i))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('L')  # single channel
        if self.transform:
            img = self.transform(img)
        return img, label

    def get_class_samples(self):
        """Return dict class_idx -> list of filepaths (or indices)"""
        d = defaultdict(list)
        for path, cls in self.samples:
            d[cls].append(path)
        return d

# Utility: build support set and query set (non-episodic: choose K samples per class)
def build_support_query(dataset: GAFImageDataset, K=5, M=15, classes=None, seed=None):
    """
    returns: support_images (tensor list), support_labels, query_images, query_labels
    This loads images into memory; for large datasets adapt to lazy-loading.
    """
    if seed is not None:
        random.seed(seed)
    class_samples = dataset.get_class_samples()
    if classes is None:
        classes = sorted(class_samples.keys())
    support_imgs, support_labels = [], []
    query_imgs, query_labels = [], []
    for cls in classes:
        paths = class_samples[cls].copy()
        random.shuffle(paths)
        support_paths = paths[:K]
        query_paths = paths[K:K+M]
        # load via dataset transform
        for p in support_paths:
            img = Image.open(p).convert('L')
            img = dataset.transform(img)
            support_imgs.append(img)
            support_labels.append(cls)
        for p in query_paths:
            img = Image.open(p).convert('L')
            img = dataset.transform(img)
            query_imgs.append(img)
            query_labels.append(cls)
    support_imgs = torch.stack(support_imgs)
    query_imgs = torch.stack(query_imgs)
    support_labels = torch.tensor(support_labels, dtype=torch.long)
    query_labels = torch.tensor(query_labels, dtype=torch.long)
    return support_imgs, support_labels, query_imgs, query_labels
