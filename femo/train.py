"""One training run: fit on source speakers, select on held-out source speakers."""
import copy

import numpy as np
import torch
import torch.nn.functional as F

from .dg import DomainCritic, GroupDRO, class_coral
from .metrics import macro_f1
from .models import FusionNet

METHODS = ["erm", "coral", "dann", "groupdro", "mixup", "wa"]


def standardise(x, train):
    mu, sd = x[train].mean(0), x[train].std(0)
    return ((x - mu) / np.where(sd < 1e-8, 1.0, sd)).astype(np.float32)


def balanced_batch(cells, size, rng):
    """Draw (domain, class) cells uniformly, then a clip inside each cell."""
    picks = rng.integers(len(cells), size=size)
    return np.array([cells[i][rng.integers(len(cells[i]))] for i in picks])


def predict(model, a, v):
    model.eval()
    with torch.no_grad():
        return model(a, v)["logits"].argmax(1).numpy()


def fit(data, domains, split, fusion, method, seed=0, lr=1e-3, strength=1.0,
        p=0.3, alpha=0.5, modality_dropout=0.0, epochs=60, patience=10,
        batch=192):
    """Return (validation macro-F1, test predictions, fitted model)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train, val, test = split
    a = torch.from_numpy(standardise(data["audio"], train))
    v = torch.from_numpy(standardise(data["video"], train))
    y = torch.from_numpy(data["y"]).long()
    _, dom = np.unique(domains[train], return_inverse=True)
    n_dom = int(dom.max()) + 1
    d = torch.zeros(len(y), dtype=torch.long)
    d[train] = torch.from_numpy(dom).long()
    cells = [train[(dom == k) & (data["y"][train] == c)]
             for k in range(n_dom) for c in range(6)]
    cells = [c for c in cells if len(c)]

    model = FusionNet(a.shape[1], v.shape[1], fusion, p=p,
                      modality_dropout=modality_dropout)
    params = list(model.parameters())
    critics = None
    if method == "dann":
        critics = torch.nn.ModuleList([DomainCritic(128, n_dom) for _ in "av"])
        params += list(critics.parameters())
    dro = GroupDRO(n_dom, eta=0.01 * strength) if method == "groupdro" else None
    opt = torch.optim.Adam(params, lr=lr, weight_decay=1e-4)

    best, best_state, wait, average, n_avg = -1.0, None, 0, None, 0
    steps = max(len(train) // batch, 1)
    for epoch in range(epochs):
        model.train()
        for _ in range(steps):
            i = torch.from_numpy(balanced_batch(cells, batch, rng))
            xa, xv, yi, di = a[i], v[i], y[i], d[i]
            if method == "mixup":
                lam = float(rng.beta(0.2 * strength, 0.2 * strength))
                j = torch.from_numpy(rng.permutation(len(i)))
                xa = lam * xa + (1 - lam) * xa[j]
                xv = lam * xv + (1 - lam) * xv[j]
            out = model(xa, xv)

            def ce(target):
                return sum(w * F.cross_entropy(out[k], target, reduction="none")
                           for k, w in [("logits", 1.0), ("logits_a", alpha),
                                        ("logits_v", alpha)] if k in out)

            per = ce(yi)
            if method == "mixup":
                per = lam * per + (1 - lam) * ce(yi[j])
            loss = dro(per, di) if dro else per.mean()
            if method == "coral":
                loss = loss + strength * sum(class_coral(out[k], yi, di)
                                             for k in ("h_a", "h_v") if k in out)
            if critics is not None:
                ramp = 2 / (1 + np.exp(-10 * epoch / epochs)) - 1
                for critic, key in zip(critics, ["h_a", "h_v"]):
                    if key in out:
                        loss = loss + F.cross_entropy(
                            critic(out[key], ramp * strength), di)
            opt.zero_grad()
            loss.backward()
            opt.step()

        candidate = model
        if method == "wa" and epoch >= 5:  # running mean of epoch weights
            n_avg += 1
            if average is None:
                average = copy.deepcopy(model)
            else:
                with torch.no_grad():
                    for s, q in zip(average.parameters(), model.parameters()):
                        s += (q - s) / n_avg
            candidate = average
        score = macro_f1(data["y"][val], predict(candidate, a[val], v[val]))
        if method == "wa" and epoch < 5:
            continue
        if score > best:
            best, best_state, wait = score, copy.deepcopy(candidate.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return best, predict(model, a[test], v[test]), model
