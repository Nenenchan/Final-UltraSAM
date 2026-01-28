import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset

from data.preprocess import resize_and_normalize, mask_to_bbox


class BUSIDataset(Dataset):
    def __init__(self, root_dir, image_size=1024):
        self.image_dir = os.path.join(root_dir, "images")
        self.mask_dir = os.path.join(root_dir, "masks")
        self.image_size = image_size

        self.images = sorted(os.listdir(self.image_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]

        img_path = os.path.join(self.image_dir, img_name)
        name, ext = os.path.splitext(img_name)
        mask_path = os.path.join(self.mask_dir, name + "_mask" + ext)


        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = (mask > 0).astype(np.uint8)

        image = resize_and_normalize(image, self.image_size)
        mask = cv2.resize(mask, (self.image_size, self.image_size),
                          interpolation=cv2.INTER_NEAREST)

        bbox = mask_to_bbox(mask)
        if bbox is None:
            bbox = np.array([0, 0, self.image_size - 1, self.image_size - 1],
                            dtype=np.float32)

        # to tensor
        image = torch.from_numpy(image).permute(2, 0, 1)  # (3, H, W)
        mask = torch.from_numpy(mask).unsqueeze(0).float()  # (1, H, W)
        bbox = torch.from_numpy(bbox)

        return {
            "image": image,
            "mask": mask,
            "bbox": bbox
        }
