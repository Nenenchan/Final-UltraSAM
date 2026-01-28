import os
import cv2
import torch
import glob
from torch.utils.data import Dataset, DataLoader
import kagglehub

# 1. 下载数据集
path = kagglehub.dataset_download("sabahesaraki/breast-ultrasound-images-dataset")
# 实际数据通常在下载路径的 'Dataset_BUSI_with_GT' 文件夹下
data_root = os.path.join(path, "Dataset_BUSI_with_GT")

print(f"数据集已就绪，根目录: {data_root}")

# 2. 修改后的 Dataset 类
class BUSIDataset(Dataset):
    def __init__(self, root_dir, mode='train', transform=None):
        self.image_pairs = []
        # 遍历三个类别文件夹：benign, malignant, normal
        categories = ['benign', 'malignant', 'normal']
        
        for cat in categories:
            cat_path = os.path.join(root_dir, cat)
            if not os.path.exists(cat_path):
                continue
            
            # 获取该目录下所有原图（不带 _mask 的 png 文件）
            all_imgs = glob.glob(os.path.join(cat_path, "*.png"))
            images = [f for f in all_imgs if "_mask" not in f]
            
            for img_path in images:
                # 匹配对应的 mask(s)
                # BUSI 有些图片有多个 mask (例如 mask_1, mask_2)，需要合并
                mask_pattern = img_path.replace(".png", "_mask*.png")
                mask_list = glob.glob(mask_pattern)
                
                if mask_list:
                    self.image_pairs.append((img_path, mask_list))

        # 简单的训练/测试集切分 (第1-2周快速基准测试用)
        if mode == 'train':
            self.image_pairs = self.image_pairs[:int(0.8 * len(self.image_pairs))]
        else:
            self.image_pairs = self.image_pairs[int(0.8 * len(self.image_pairs)):]

    def __len__(self):
        return len(self.image_pairs)

    def __getitem__(self, idx):
        img_path, mask_paths = self.image_pairs[idx]
        
        # 读取并预处理图像 (适配 SAM 的 1024x1024 输入)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (1024, 1024))
        
        # 合并并处理 Mask
        combined_mask = None
        for mp in mask_paths:
            m = cv2.imread(mp, 0)
            if combined_mask is None:
                combined_mask = m
            else:
                combined_mask = cv2.bitwise_or(combined_mask, m)
        
        combined_mask = cv2.resize(combined_mask, (1024, 1024), interpolation=cv2.INTER_NEAREST)
        
        # 归一化处理
        image_tensor = torch.tensor(image).permute(2, 0, 1).float() / 255.0
        mask_tensor = torch.tensor(combined_mask).float() / 255.0  # 形状 [1024, 1024]
        
        return image_tensor, mask_tensor.unsqueeze(0), img_path