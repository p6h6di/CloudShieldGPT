"""Feature attribution for detector decisions.

Uses gradient × input on the record branch: the gradient of the predicted
class logit with respect to the 42 scaled input features, multiplied by the
features themselves. This attributes the decision to telemetry the analyst can
actually go and look at, rather than to a latent dimension.

Falls back to signed deviation from the training baseline when gradients are
unavailable (e.g. explaining a stored prediction without the model loaded).
"""
from __future__ import annotations

import numpy as np
import torch


def saliency(model, x: np.ndarray, seq: np.ndarray, g: np.ndarray, target: int | None = None) -> np.ndarray:
    """(n_features,) attribution for a single record."""
    model.eval()
    xt = torch.from_numpy(np.array(x[None, :], dtype=np.float32)).requires_grad_(True)
    st = torch.from_numpy(np.array(seq[None, ...], dtype=np.float32))
    gt = torch.from_numpy(np.array(g[None, :], dtype=np.float32))

    logits = model(xt, st, gt)
    cls = int(logits.argmax(-1)) if target is None else int(target)
    model.zero_grad(set_to_none=True)
    logits[0, cls].backward()
    grad = xt.grad.detach().numpy()[0]
    return grad * x


def batch_saliency(model, x: np.ndarray, seq: np.ndarray, g: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """(B, n_features) attributions for a batch, one backward pass total."""
    model.eval()
    xt = torch.from_numpy(np.ascontiguousarray(x)).float().requires_grad_(True)
    st = torch.from_numpy(np.ascontiguousarray(seq)).float()
    gt = torch.from_numpy(np.ascontiguousarray(g)).float()

    logits = model(xt, st, gt)
    selected = logits.gather(1, torch.from_numpy(targets.astype(np.int64))[:, None]).sum()
    model.zero_grad(set_to_none=True)
    selected.backward()
    return xt.grad.detach().numpy() * x


def deviation_attribution(x_scaled: np.ndarray) -> np.ndarray:
    """Baseline-free fallback: the scaled features are already z-scores against
    the (predominantly benign) training distribution."""
    return np.asarray(x_scaled, dtype=np.float32)
