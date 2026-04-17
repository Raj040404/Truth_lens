import torch
import torch.nn as nn

class GatedCrossModalFusion(nn.Module):
    """
    Novelty: explicitly gates text vs image importance based on domain context.
    """
    def __init__(self, input_dim=512, hidden_dim=256):
        super(GatedCrossModalFusion, self).__init__()
        
        # Cross-Attention mechanism simulation using Gates
        self.text_gate = nn.Linear(input_dim * 2, 1)
        self.image_gate = nn.Linear(input_dim * 2, 1)
        
        self.fused_net = nn.Sequential(
            nn.Linear(input_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

    def forward(self, text_emb, image_emb, is_medical=False):
        # Concatenate Features
        combined = torch.cat((text_emb, image_emb), dim=1)
        
        # Calculate Gates
        g_t = torch.sigmoid(self.text_gate(combined))
        g_i = torch.sigmoid(self.image_gate(combined))
        
        # Medical Domain Bias (Novelty):
        # Neural bias towards text evidence for medical claims
        if is_medical:
            g_t = g_t * 1.2 # Boost text attention
        
        # Apply Gating
        weighted_text = text_emb * g_t
        weighted_image = image_emb * g_i
        
        # Fuse
        fused_input = torch.cat((weighted_text, weighted_image), dim=1)
        output = self.fused_net(fused_input)
        
        return output
