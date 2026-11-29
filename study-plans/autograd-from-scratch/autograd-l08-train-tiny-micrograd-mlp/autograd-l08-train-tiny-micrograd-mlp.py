import torch

def train_tiny_micrograd_mlp(inputs: torch.Tensor, targets: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor], learning_rate: float, steps: int) -> tuple:
    """
    Returns final predictions, final loss, trained weights, trained biases, and pre-update loss history.
    """
    weights = [weight.clone() for weight in weights]
    biases = [bias.clone() for bias in biases]
    
    if targets.ndim == 1:
        targets = targets.unsqueeze(-1)  # [bs] → [bs, 1]
        
    with torch.no_grad():
        losses = []
        for step in range(steps+1):
            activations = [inputs]
            for weight, bias in zip(weights, biases):
                h = torch.tanh(activations[-1] @weight.T + bias)
                activations.append(h)
            loss = torch.sum(torch.pow(h - targets, 2))

            if step == steps:
                break

            losses.append(loss)
            grad_h = 2 * (activations[-1] - targets)
            for idx in range(len(weights)-1, -1, -1):
                weight = weights[idx]
                bias = biases[idx]
                h_prev, h = activations[idx], activations[idx+1]

                grad = grad_h * (1 - h.square())
                grad_w = grad.T @ h_prev
                grad_b = grad.sum(dim=0)
                grad_h = grad @ weight

                weight -= learning_rate * grad_w
                bias -= learning_rate * grad_b
        return (activations[-1].squeeze(-1), loss, weights, biases, losses)
   