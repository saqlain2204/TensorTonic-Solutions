import torch

def mlp_forward(inputs: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor]) -> tuple:
    """
    Returns the final output tensor and a list of layer-output tensors.
    """
    layer_outputs = []
    x = inputs

    for i in range(len(weights)):
        x = torch.mv(weights[i], x) + biases[i]
        x = torch.tanh(x)
        layer_outputs.append(x)

    return x, layer_outputs
    
