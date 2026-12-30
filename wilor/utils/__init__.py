import torch


def recursive_to(batch, target):
    """Transfer all tensors in a batch to the target device."""
    if isinstance(batch, dict):
        return {key: recursive_to(value, target) for key, value in batch.items()}
    if isinstance(batch, torch.Tensor):
        return batch.to(target)
    if isinstance(batch, list):
        return [recursive_to(value, target) for value in batch]
    return batch
