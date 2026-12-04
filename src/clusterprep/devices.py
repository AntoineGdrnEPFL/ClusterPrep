"""Validated execution devices; explicit requests never silently fall back."""
import re
import torch


def resolve_device(requested='auto'):
    """Return a torch.device, respecting CUDA_VISIBLE_DEVICES numbering."""
    name = str(requested)
    mps = getattr(torch.backends, 'mps', None)
    if name == 'auto':
        name = ('cuda' if torch.cuda.is_available() else
                'mps' if mps is not None and mps.is_available() else 'cpu')
    if not re.fullmatch(r'cpu|mps|cuda(?::[0-9]+)?', name):
        raise ValueError(f'Invalid device {name!r}; expected auto, cpu, mps, cuda or cuda:N')
    if name == 'mps' and (mps is None or not mps.is_available()):
        raise ValueError('Requested MPS device is unavailable; use cpu or an available CUDA device')
    if name.startswith('cuda'):
        if not torch.cuda.is_available():
            raise ValueError(f'Requested {name} is unavailable: PyTorch cannot access CUDA')
        index = int(name.split(':')[1]) if ':' in name else torch.cuda.current_device()
        if index >= torch.cuda.device_count():
            raise ValueError(f'Requested {name}; only {torch.cuda.device_count()} CUDA devices are visible')
    return torch.device(name)
