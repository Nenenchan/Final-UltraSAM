# models/sam_backbone.py
import torch
import torch.nn as nn

from segment_anything import sam_model_registry


class SAMBackbone(nn.Module):
    def __init__(self, sam_type="vit_b", checkpoint=None, device="cuda"):
        super().__init__()

        self.sam = sam_model_registry[sam_type](checkpoint=checkpoint)
        self.sam.to(device)

        # 冻结 ViT Encoder
        for p in self.sam.image_encoder.parameters():
            p.requires_grad = False

        self.image_encoder = self.sam.image_encoder
        self.prompt_encoder = self.sam.prompt_encoder
        self.mask_decoder = self.sam.mask_decoder

    @torch.no_grad()
    def encode_image(self, image):
        """
        image: (B, 3, H, W)
        """
        return self.image_encoder(image)

    def forward(self, image, boxes):
        """
        image: (B, 3, H, W)
        boxes: (B, 4)
        """
        image_embeddings = self.image_encoder(image)

        sparse_embeddings, dense_embeddings = self.prompt_encoder(
            points=None,
            boxes=boxes,
            masks=None
        )

        low_res_masks, _ = self.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False
        )

        return low_res_masks
