"""Reconstruct a recurrent baseline from the slide title. No external NLTK downloads."""

from collections import Counter
import json
import re
import numpy as np
import torch
from torch import nn
from nltk.tokenize import TweetTokenizer
from safetensors.torch import save_file, load_file
from crisissignal.models.help_tune import OUT, CAL, candidate
from crisissignal.evaluation.help_eval import FILES, packets

tokenizer = TweetTokenizer(preserve_case=False, strip_handles=True, reduce_len=True)


def words(text):
    return tokenizer.tokenize(re.sub(r"https?://\S+|\d+", " ", text))[:64] or ["?"]


class CourseRNN(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.emb = nn.Embedding(n, 64, padding_idx=0)
        self.rnn = nn.GRU(64, 64, batch_first=True)
        self.head = nn.Linear(64, 2)

    def forward(self, x):
        h, _ = self.rnn(self.emb(x))
        return self.head(h[torch.arange(len(x)), (x != 0).sum(1) - 1])


def encode(rows, vocab):
    x = torch.zeros((len(rows), 64), dtype=torch.long)
    for i, r in enumerate(rows):
        ids = [vocab.get(w, 1) for w in words(r["text"])]
        x[i, : len(ids)] = torch.tensor(ids)
    return x


def fit(rows, labels):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    train = [r for r in rows if r["event"] not in CAL]
    human = [r for r in train if r["event"] in FILES]
    pos = [r for r in human if r["broad"]]
    neg = [r for r in human if not r["broad"]]
    wide = pos + [neg[i] for i in rng.choice(len(neg), 2 * len(pos), replace=False)]
    narrow = [
        r for r in train if labels.get(r["key"]) in ("request", "distress", "other")
    ]
    all_rows = wide + narrow
    vocab = {
        w: i + 2
        for i, (w, _) in enumerate(
            Counter(w for r in all_rows for w in words(r["text"])).most_common(12000)
        )
    }
    x = encode(all_rows, vocab)
    y = torch.tensor(
        [r["broad"] for r in wide] + [labels[r["key"]] == "request" for r in narrow],
        dtype=torch.float,
    )
    model = CourseRNN(len(vocab) + 2)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    narrow_ids = np.arange(len(wide), len(all_rows))
    positive = narrow_ids[y[narrow_ids].numpy() > 0]
    for _ in range(8):
        order = rng.permutation(
            np.r_[np.arange(len(all_rows)), np.tile(positive, 18), narrow_ids]
        )
        for batch in range(0, len(order), 64):
            ids = order[batch : batch + 64]
            logits = model(x[ids])[
                torch.arange(len(ids)), torch.tensor(ids >= len(wide)).long()
            ]
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
    dev = [
        r
        for r in rows
        if r["event"] in CAL and labels.get(r["key"]) == "request" and candidate(r)
    ]
    threshold = model(encode(dev, vocab)).mean(1).min().item()
    OUT.mkdir(exist_ok=True, parents=True)
    save_file(model.state_dict(), str(OUT / "course.safetensors"))
    (OUT / "course.json").write_text(json.dumps(dict(vocab=vocab, threshold=threshold)))
    print("Training and calibration counts", len(wide), len(narrow), len(dev))


@torch.no_grad()
def detect(rows):
    config = json.loads((OUT / "course.json").read_text())
    model = CourseRNN(len(config["vocab"]) + 2)
    model.load_state_dict(load_file(str(OUT / "course.safetensors")))
    x = encode(rows, config["vocab"])
    return (
        {i for i, v in enumerate(model(x).mean(1).tolist()) if v >= config["threshold"]}
        if rows
        else set()
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    train, labels, _, _ = packets()
    fit(train, labels)
