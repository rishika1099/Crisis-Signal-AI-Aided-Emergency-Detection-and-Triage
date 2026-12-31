"""Fit two BGE heads on human humanitarian tags and narrower provisional intent."""

import json, re, sys
from contextlib import redirect_stdout
import numpy as np
import torch
from torch import nn
from safetensors.torch import save_file, load_file
from crisissignal.evaluation.help_eval import FILES, ROOT, packets, EXTRA
from crisissignal.models.hard_cache import backbone, cache, DEVICE
from crisissignal.models.hard_train import batches
from crisissignal.triage.help_requests import intent

OUT = ROOT / "data/requests"
WEIGHTS = OUT / "help.safetensors"
CAL = {"maria", "saugus", "stem", "florence"}


def explicit(r):
    return intent(r["text"]) in ("direct", "relay")


def candidate(r):
    return (
        explicit(r) or intent(r["text"]) == "distress" or bool(EXTRA.search(r["text"]))
    )


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = backbone("bge").encoder.layer[-1]
        self.head = nn.Sequential(nn.LayerNorm(384), nn.Dropout(0.1), nn.Linear(384, 2))

    def forward(self, x, mask):
        bias = torch.zeros_like(mask, dtype=x.dtype).masked_fill(
            ~mask, torch.finfo(x.dtype).min
        )
        return self.head(self.block(x, attention_mask=bias[:, None, None, :])[:, 0])


def predict(model, rows):
    if not rows:
        return np.array([])
    with redirect_stdout(sys.stderr):
        data = cache(rows, "bge")
    model.eval()
    with torch.no_grad():
        scores = torch.cat(
            [model(x, m) for _, x, m in batches(np.arange(len(rows)), data, False)]
        )
        return scores.mean(1).cpu().numpy()


def fit(rows, labels):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    train = [r for r in rows if r["event"] not in CAL]
    broad = [r for r in train if r["event"] in FILES]
    pos = [r for r in broad if r["broad"]]
    neg = [r for r in broad if not r["broad"]]
    narrow = [
        r for r in train if labels.get(r["key"]) in ("request", "distress", "other")
    ]
    selected = (
        pos
        + [neg[i] for i in rng.choice(len(neg), len(pos) * 2, replace=False)]
        + narrow
    )
    # The two targets can disagree. Backpropagate only the applicable head.
    split = len(selected) - len(narrow)
    target = np.array(
        [
            r["broad"] if i < split else labels[r["key"]] == "request"
            for i, r in enumerate(selected)
        ]
    )
    indexes = np.arange(len(selected))
    positive = indexes[(indexes >= split) & target]
    print("human", split, len(pos), "narrow", len(narrow), len(positive), flush=True)
    store = cache(selected, "bge")
    net = Model().to(DEVICE)
    opt = torch.optim.AdamW(
        [
            dict(params=net.block.parameters(), lr=6e-5),
            dict(params=net.head.parameters(), lr=0.001),
        ],
        foreach=False,
    )
    for epoch in range(4):
        net.train()
        order = rng.permutation(
            np.r_[indexes, np.tile(positive, 18), indexes[indexes >= split]]
        )
        for idx, x, m in batches(order, store, True):
            opt.zero_grad()
            h = net(x, m)
            logits = h[
                torch.arange(len(idx), device=DEVICE),
                torch.as_tensor((idx >= split).astype(int), device=DEVICE),
            ]
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, torch.tensor(target[idx], device=DEVICE, dtype=torch.float32)
            )
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        print("epoch", epoch + 1, flush=True)
    dev = [
        r
        for r in rows
        if r["event"] in CAL and labels.get(r["key"]) == "request" and candidate(r)
    ]
    scores = predict(net, dev)
    threshold = float(min(scores))
    info = dict(
        human=split,
        human_positive=len(pos),
        narrow=len(narrow),
        narrow_positive=len(positive),
        calibration=len(dev),
        threshold=threshold,
    )
    print(info, flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    save_file(net.state_dict(), str(WEIGHTS))
    (OUT / "help_config.json").write_text(json.dumps(info))
    return net, info


def restore():
    net = Model().to(DEVICE)
    net.load_state_dict(load_file(str(WEIGHTS)))
    return net, json.loads((OUT / "help_config.json").read_text())


def classify(net, info, rows):
    idx = [i for i, r in enumerate(rows) if candidate(r)]
    scores = predict(net, [rows[i] for i in idx])
    return {i for i, s in zip(idx, scores) if s >= info["threshold"]}


if __name__ == "__main__":
    torch.set_num_threads(4)
    rows, labels, _, _ = packets()
    fit(rows, labels)
