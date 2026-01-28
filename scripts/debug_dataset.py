# scripts/debug_dataset.py
from data.dataset import BUSIDataset
import matplotlib.pyplot as plt

dataset = BUSIDataset("data/BUSI")
sample = dataset[0]

img = sample["image"].permute(1, 2, 0).numpy()
mask = sample["mask"][0].numpy()
bbox = sample["bbox"]

plt.imshow(img)
plt.gca().add_patch(
    plt.Rectangle(
        (bbox[0], bbox[1]),
        bbox[2] - bbox[0],
        bbox[3] - bbox[1],
        edgecolor="r",
        fill=False,
        linewidth=2
    )
)
plt.savefig("debug_dataset.png", dpi=200)
print("Saved debug_dataset.png")
