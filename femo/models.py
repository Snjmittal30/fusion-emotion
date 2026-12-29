"""Early, late and gated fusion over two frozen descriptors, plus unimodal baselines."""
import torch
from torch import nn


def block(n_in, n_out, p):
    return nn.Sequential(nn.Linear(n_in, n_out), nn.ReLU(), nn.Dropout(p))


class FusionNet(nn.Module):
    def __init__(self, dim_a, dim_v, fusion="gated", hidden=128, p=0.3,
                 modality_dropout=0.0, n_classes=6):
        super().__init__()
        self.fusion, self.md = fusion, modality_dropout
        if fusion in ("audio", "video"):
            self.enc = block(dim_a if fusion == "audio" else dim_v, hidden, p)
            self.head = nn.Linear(hidden, n_classes)
            return
        self.enc_a, self.enc_v = block(dim_a, hidden, p), block(dim_v, hidden, p)
        self.head_a = nn.Linear(hidden, n_classes)
        self.head_v = nn.Linear(hidden, n_classes)
        if fusion == "early":
            self.head = nn.Sequential(block(2 * hidden, hidden, p),
                                      nn.Linear(hidden, n_classes))
        elif fusion == "gated":
            self.gate = nn.Linear(2 * hidden, hidden)
            self.head = nn.Sequential(block(hidden, hidden, p),
                                      nn.Linear(hidden, n_classes))
        elif fusion != "late":
            raise ValueError(fusion)

    def forward(self, a, v):
        if self.fusion in ("audio", "video"):
            h = self.enc(a if self.fusion == "audio" else v)
            return {"logits": self.head(h), "h_a" if self.fusion == "audio" else "h_v": h}
        h_a, h_v = self.enc_a(a), self.enc_v(v)
        logit_a, logit_v = self.head_a(h_a), self.head_v(h_v)
        f_a, f_v = h_a, h_v
        if self.training and self.md > 0:  # never drops both modalities
            u = torch.rand(len(a), 1, device=a.device)
            f_a = h_a * (u >= self.md / 2)
            f_v = h_v * ~((u >= self.md / 2) & (u < self.md))
        if self.fusion == "late":
            prob = (logit_a.softmax(1) + logit_v.softmax(1)) / 2
            fused = prob.clamp_min(1e-8).log()
        elif self.fusion == "early":
            fused = self.head(torch.cat([f_a, f_v], 1))
        else:
            g = torch.sigmoid(self.gate(torch.cat([f_a, f_v], 1)))
            fused = self.head(g * f_a + (1 - g) * f_v)
        return {"logits": fused, "logits_a": logit_a, "logits_v": logit_v,
                "h_a": h_a, "h_v": h_v}
