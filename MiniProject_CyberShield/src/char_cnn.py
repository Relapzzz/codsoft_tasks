"""Character-level CNN - the deep-learning baseline for PhishGuard."""
import time

import numpy as np
import torch
from torch import nn

MAX_LEN = 200
VOCAB = 97          # 0 = padding, 1..95 = printable ASCII, 96 = anything else


def encode(urls, max_len=MAX_LEN) -> np.ndarray:
    X = np.zeros((len(urls), max_len), dtype=np.int64)
    for i, u in enumerate(urls):
        codes = [ord(c) - 31 if 32 <= ord(c) <= 126 else 96 for c in u[:max_len]]
        X[i, :len(codes)] = codes
    return X


class CharCNN(nn.Module):
    def __init__(self, emb=32, filters=128, widths=(3, 4, 5, 6)):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, emb, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(emb, filters, w) for w in widths)
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(filters * len(widths), 128),
                                  nn.ReLU(), nn.Linear(128, 1))

    def forward(self, x):
        e = self.emb(x).transpose(1, 2)                       # (batch, emb, len)
        h = torch.cat([torch.relu(c(e)).amax(dim=2) for c in self.convs], dim=1)
        return self.head(h).squeeze(1)


def train_char_cnn(urls, y, epochs=3, batch_size=256, lr=1e-3, seed=42):
    torch.manual_seed(seed)
    X = torch.from_numpy(encode(urls))
    Y = torch.tensor(np.array(y, dtype=np.float32))
    model = CharCNN()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X))
        total = 0.0
        for i in range(0, len(X), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(X[idx]), Y[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(f"  Char-CNN epoch {ep + 1}/{epochs}  loss={total / len(X):.4f}  "
              f"({time.time() - t0:.0f}s)")
    return model, time.time() - t0


@torch.no_grad()
def predict_char_cnn(model, urls, batch_size=1024) -> np.ndarray:
    model.eval()
    X = torch.from_numpy(encode(urls))
    out = [torch.sigmoid(model(X[i:i + batch_size])) for i in range(0, len(X), batch_size)]
    return torch.cat(out).numpy()
