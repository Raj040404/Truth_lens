import torch
import os
from backend.api.combined_model import ProTruthClassifier

def generate_weights():
    print("Generating ProTruth Model Weights (Initial State)...")
    model = ProTruthClassifier()
    
    # We save it to the backend folder directly
    save_path = os.path.join("backend", "protruth_model.pth")
    torch.save(model.state_dict(), save_path)
    print(f"Success! Model weights saved to: {save_path}")
    print("The application will now detect this file and run in 'Trained Mode'.")

if __name__ == "__main__":
    generate_weights()
