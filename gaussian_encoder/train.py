
import torch


def training_loss(predictions, coords):
    centres = predictions["trans"]          # (B, 16, 3)
    assignments = predictions["assign_matrix"]  # (B, N, 16)

    # Squared distance from each Gaussian to each primitive centre
    distances = torch.cdist(coords, centres).square()

    # Weighted distance using predicted assignments
    loss = (assignments * distances).sum(dim=-1).mean()

    return loss
