import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor

class CustomImageModel(nn.Module):
    def __init__(self, model_name="openai/clip-vit-base-patch32", projection_dim=512):
        super(CustomImageModel, self).__init__()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name)
        # Re-project CLIP vision features to ensure compatibility with our training objective
        self.projection = nn.Sequential(
             nn.Linear(512, projection_dim),
             nn.ReLU()
        )

    def forward(self, images):
        inputs = self.processor(images=images, return_tensors="pt")
        outputs = self.model.get_image_features(**inputs)
        return self.projection(outputs)
