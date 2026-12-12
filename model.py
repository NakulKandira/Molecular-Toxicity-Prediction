import torch
import torch.nn as nn

class ToxicityNN(nn.Module):
    """
    A feedforward neural network (Multilayer Perceptron) for toxicity prediction.
    Architecture:
    - Input layer
    - Linear (input_dim -> hidden_dim1), ReLU, Dropout (dropout_rate)
    - Linear (hidden_dim1 -> hidden_dim2), ReLU, Dropout (dropout_rate)
    - Linear (hidden_dim2 -> 1), Sigmoid (for binary classification)
    """
    def __init__(self, input_dim, hidden_dim1=512, hidden_dim2=256, dropout_rate=0.3):
        super(ToxicityNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim1),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim2, 1),
            nn.Sigmoid() # Output a probability between 0 and 1
        )

    def forward(self, x):
        return self.net(x)

if __name__ == "__main__":
    # Example usage:
    input_dim = 100 # Example input dimension
    # Using default hidden dimensions and dropout for standalone test
    model = ToxicityNN(input_dim)
    print("Model architecture (ToxicityNN - MLP):")
    print(model)

    # Test with a dummy input
    dummy_input = torch.randn(1, input_dim) # Batch size of 1
    output = model(dummy_input)
    print(f"\nOutput shape for dummy input: {output.shape}")
    print(f"Dummy output (probability): {output.item():.4f}")
