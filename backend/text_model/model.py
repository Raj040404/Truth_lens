import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

class CustomTextModel(nn.Module):
    def __init__(self, model_name="roberta-base", projection_dim=512):
        super(CustomTextModel, self).__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        # Custom projection head for our fusion space
        self.projection = nn.Sequential(
            nn.Linear(768, projection_dim), 
            nn.LayerNorm(projection_dim),
            nn.GELU()
        )

    def forward(self, text_list):
        inputs = self.tokenizer(text_list, return_tensors="pt", padding=True, truncation=True, max_length=128)
        outputs = self.encoder(**inputs)
        # Use CLS token representation
        cls_token = outputs.last_hidden_state[:, 0, :]
        projected = self.projection(cls_token)
        return projected
