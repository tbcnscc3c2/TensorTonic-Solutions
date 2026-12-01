import torch

def mlp_forward(inputs: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor]) -> tuple:
    """
    Returns the final output tensor and a list of layer-output tensors.
    """
    activations = [inputs]
    for w, b in zip(weights, biases):
        h = torch.tanh(activations[-1] @ w.T + b)
        activations.append(h)
    return (activations[-1], activations[1:])