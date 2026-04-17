import torch
from torch.utils.data import Dataset, DataLoader
import random

class FakeNewsDataset(Dataset):
    """
    Custom Dataset Loader for multimodal fake news data.
    """
    def __init__(self, mode="train"):
        self.mode = mode
        # In a real scenario, load JSON/CSV files here.
        # Simulating data for "from scratch" demonstration.
        self.data = []
        for i in range(100):
            is_medical = random.choice([True, False])
            label = random.randint(0, 1) # 0: Real, 1: Fake
            
            text = "Sample news text about " + ("cancer treatment" if is_medical else "politics")
            # Logic to secure high-risk medical fake news
            if is_medical and label == 1:
                text = "Drink bleach to cure cancer immediately."
            
            self.data.append({
                "text": text,
                "image": torch.randn(3, 224, 224), # Simulated image tensor
                "label": label,
                "is_medical": is_medical
            })

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return {
            "text": item["text"],
            "image": item["image"],
            "label": torch.tensor(item["label"], dtype=torch.long),
            "is_medical": item["is_medical"]
        }

def get_loader(batch_size=32, mode="train"):
    dataset = FakeNewsDataset(mode=mode)
    return DataLoader(dataset, batch_size=batch_size, shuffle=(mode == "train"))
