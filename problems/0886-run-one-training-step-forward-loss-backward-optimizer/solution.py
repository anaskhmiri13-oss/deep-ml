import torch
import torch.nn as nn
import torch.nn.functional as F

def train_one_step(model: nn.Module, x: torch.Tensor, y: torch.Tensor, lr: float) -> float:
    optimizer=torch.optim.SGD(model.parameters(),lr)
    optimizer.zero_grad()
    predictions=model(x)
    loss = F.mse_loss(predictions, y)
    loss.backward()
    loss_value=loss.item()
    optimizer.step()
    return loss_value

