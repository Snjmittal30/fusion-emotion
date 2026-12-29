"""Domain-generalization terms. All use source speakers only."""
import itertools

import torch
from torch import nn


def cov(x):
    x = x - x.mean(0, keepdim=True)
    return x.T @ x / max(len(x) - 1, 1)


def class_coral(h, y, d, n_classes=6):
    """Mean and covariance gap between domain pairs, within each class."""
    total, pairs = h.new_zeros(()), 0
    for c in range(n_classes):
        groups = [h[(y == c) & (d == k)] for k in d.unique()]
        stats = [(g.mean(0), cov(g)) for g in groups if len(g) > 1]
        for (m1, c1), (m2, c2) in itertools.combinations(stats, 2):
            # averaged over dimensions so that beta does not depend on width
            total = total + (m1 - m2).pow(2).mean() + (c1 - c2).pow(2).mean()
            pairs += 1
    return total / max(pairs, 1)


class _Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


class DomainCritic(nn.Module):
    """DANN discriminator behind a gradient-reversal layer."""

    def __init__(self, hidden, n_domains):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_domains))

    def forward(self, h, lam):
        return self.net(_Reverse.apply(h, lam))


class GroupDRO:
    """Exponentiated-gradient weights over domains (Sagawa et al., 2020)."""

    def __init__(self, n_domains, eta):
        self.q, self.eta = torch.ones(n_domains) / n_domains, eta

    def __call__(self, losses, d):
        per = torch.stack([losses[d == k].mean() if (d == k).any()
                           else losses.new_zeros(()) for k in range(len(self.q))])
        self.q = self.q * torch.exp(self.eta * per.detach())
        self.q = self.q / self.q.sum()
        return (self.q * per).sum()
