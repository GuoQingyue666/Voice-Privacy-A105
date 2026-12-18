"""Independent implementation of Karimov et al. (Interspeech 2025), eqs 12-14."""
import torch
import torch.nn.functional as F


def tile(patch, length):
    if patch.ndim != 1 or patch.numel() == 0 or length < 1:
        raise ValueError('Expected nonempty 1D patch and positive length')
    return patch.repeat((length + patch.numel() - 1) // patch.numel())[:length]


def exp_tv(patch):
    # Eq.13 has an ambiguous final index; use valid adjacent pairs, divide by l.
    x, y = patch[:-1], patch[1:]
    term = torch.where(y.abs() > x.abs(), torch.expm1(y.abs() - x.abs()),
                       torch.where(y.sign() != x.sign(), torch.expm1(y.abs()), torch.zeros_like(y)))
    return term.sum() / patch.numel()


def objective(clean_embedding, protected_embedding, patch, mode='exp_tv', weight=30.):
    fooling = F.cosine_similarity(clean_embedding, protected_embedding, dim=-1).mean()
    penalty = exp_tv(patch) if mode == 'exp_tv' else patch.norm() / patch.numel()
    return fooling + weight * penalty
