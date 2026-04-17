import torch
import torch.nn as nn
from backend.text_model.model import CustomTextModel
from backend.image_model.model import CustomImageModel
from backend.fusion.gated_fusion import GatedCrossModalFusion

class ProTruthClassifier(nn.Module):
    def __init__(self, weights_path=None):
        super(ProTruthClassifier, self).__init__()
        self.text_model = CustomTextModel()
        self.image_model = CustomImageModel()
        self.fusion = GatedCrossModalFusion()
        
        # Final head takes Fused(256) + LLM_Score(1)
        self.head = nn.Sequential(
            nn.Linear(256 + 1, 128),
            nn.LeakyReLU(),
            nn.Linear(128, 64),
            nn.LeakyReLU(),
            nn.Linear(64, 2) # Real/Fake
        )
        self.risk_head = nn.Sequential(
             nn.Linear(256, 1),
             nn.Sigmoid()
        )
        
        if weights_path:
            self.load_weights(weights_path)

    def load_weights(self, path):
        try:
            state_dict = torch.load(path, map_location=torch.device('cpu'))
            # Strict=False allows us to load partial matches if architecture varies slightly
            self.load_state_dict(state_dict, strict=False)
            print(f"Successfully loaded model weights from {path}")
        except Exception as e:
            print(f"Warning: Could not load weights from {path}. Using random initialization. Error: {e}")

    def forward(self, text, images, llm_score, is_medical=False):
        # 1. Encode
        t_emb = self.text_model(text)
        
        if images is not None:
            i_emb = self.image_model(images)
        else:
            i_emb = torch.zeros_like(t_emb) # Handle missing modality

        # 2. Fuse
        fused = self.fusion(t_emb, i_emb, is_medical)

        # 3. Classify
        # Append LLM score to embedding
        if isinstance(llm_score, torch.Tensor):
            llm_tensor = llm_score.view(-1, 1).to(fused.device)
        else:
            llm_tensor = torch.tensor([[llm_score]]).to(fused.device)
            # Expand to batch size if needed
            if fused.shape[0] > 1:
                llm_tensor = llm_tensor.expand(fused.shape[0], -1)

        combined = torch.cat((fused, llm_tensor), dim=1)
        
        logits = self.head(combined)
        risk = self.risk_head(fused)
        
        return logits, risk
