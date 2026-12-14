"""
Member 3 - MLP Architecture Implementation


import torch
import torch.nn as nn


class TSP_MLP(nn.Module):
    """MLP that predicts the next city from 200 input features."""

    def __init__(self, input_size=200, hidden1=128, hidden2=64, output_size=100):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, output_size)
        )

    def forward(self, x):
        # Return raw logits. CrossEntropyLoss applies log-softmax internally.
        return self.layers(x)


def main():
    model = TSP_MLP()

    # One example input with 200 features.
    sample_input = torch.randn(1, 200)

    # Test the forward pass.
    logits = model(sample_input)

    print("MLP Architecture:")
    print(model)
    print("\nInput shape:", tuple(sample_input.shape))
    print("Output shape:", tuple(logits.shape))
    print("Total trainable parameters:",
          sum(p.numel() for p in model.parameters() if p.requires_grad))

    # Convert logits to probabilities only when interpreting predictions.
    probabilities = torch.softmax(logits, dim=1)
    predicted_city = torch.argmax(probabilities, dim=1).item()

    print("Probability sum:", probabilities.sum(dim=1).item())
    print("Predicted city class (0-based index):", predicted_city)


if __name__ == "__main__":
    main()
