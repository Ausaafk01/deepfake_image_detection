import os
import cv2
import torch
from torch.utils.data import Dataset

class FaceDataset(Dataset):
    def __init__(self, root, source_txt, transform=None, resize=299, bgr=False, output_index=False):
        self.root = root
        self.transform = transform
        self.resize = resize
        self.bgr = bgr
        self.output_index = output_index

        # read file list
        with open(source_txt, "r") as f:
            self.samples = [line.strip() for line in f if line.strip()]

        self.data = []
        missing_count = 0

        for rel_path in self.samples:
            full_path = os.path.normpath(os.path.join(root, rel_path))
            if not os.path.exists(full_path):
                missing_count += 1
                continue

            lower_path = full_path.lower()
            if "real" in lower_path:
                label = 0
            elif "fake" in lower_path:
                label = 1
            else:
                raise ValueError(f"Cannot infer label from path: {full_path}")

            self.data.append((full_path, label))

        if missing_count > 0:
            print(f"⚠️ {missing_count} images missing from dataset, check your paths!")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        img_path, label = self.data[index]
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform:
            # Albumentations transforms expect numpy array (HWC)
            if hasattr(self.transform, 'image'):
                # Old version safety
                augmented = self.transform(image=img)
                img = augmented["image"]
            else:
                # TorchVision transforms expect PIL image
                from PIL import Image
                img = Image.fromarray(img)
                img = self.transform(img)

        return img, label
