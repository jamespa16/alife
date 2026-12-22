"""Weight-tied recurrent brain, evaluated for every creature in one batch."""

import torch

from .config import (
    INIT_BIAS,
    INIT_FANIN,
    INIT_IN,
    INIT_OUT,
    INIT_REC,
    K_MAX,
    N_HID,
    N_IN,
    N_OUT,
)


def init_scale(device):
    """Per-gene std for founder genomes, [G], in the layout think() slices."""
    if not INIT_FANIN:
        return torch.tensor(0.5, device=device)
    parts = [
        (N_HID * N_IN, INIT_IN / N_IN**0.5),
        (N_HID * N_HID, INIT_REC / N_HID**0.5),
        (N_HID, INIT_BIAS),
        (N_OUT * N_HID, INIT_OUT / N_HID**0.5),
    ]
    return torch.cat([torch.full((n,), v, device=device) for n, v in parts])


def think(genome, loops, x, h, pad=None):
    """Run each creature's net `loops` times, starting from its hidden state `h`.

    genome: [N, G], loops: [N], x: [N, N_IN], h: [N, N_HID].
    Returns (out [N, N_OUT], new h), so memory carries over between steps.

    If loops is sorted in descending order, pass `pad` (rounds a row count up, like
    world.bucket): each pass then runs only on the leading rows still thinking,
    padded by pad() so there are few distinct shapes. Most creatures use a loop or
    two, so this skips most of the work of the later passes. Without pad every pass
    runs on all rows.
    """
    a = N_HID * N_IN
    b = a + N_HID * N_HID
    c = b + N_HID
    w_in = genome[:, :a].reshape(-1, N_HID, N_IN)
    w_rec = genome[:, a:b].reshape(-1, N_HID, N_HID)
    bias = genome[:, b:c]
    w_out = genome[:, c:].reshape(-1, N_OUT, N_HID)

    n = len(loops)
    drive = torch.bmm(w_in, x.unsqueeze(2)).squeeze(2) + bias
    # How many creatures are still thinking at each pass: one GPU sync. Stop when
    # none are (loops rarely reach K_MAX).
    passes = torch.arange(K_MAX, device=loops.device)[:, None]
    left = (loops > passes).sum(1).tolist() if n else []
    h = h.clone()  # updated in place below, by row prefix
    for i, m in enumerate(left):
        if m == 0:
            break
        p = min(pad(m), n) if pad else n
        hp = h[:p]
        h_new = torch.tanh(drive[:p] + torch.bmm(w_rec[:p], hp.unsqueeze(2)).squeeze(2))
        h[:p] = torch.where((loops[:p] > i).unsqueeze(1), h_new, hp)
    return torch.bmm(w_out, h.unsqueeze(2)).squeeze(2), h
