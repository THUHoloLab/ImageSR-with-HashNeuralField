"""AdaBelief and Adam updates for field parameters and residual translations.

Both optimizers use first- and second-moment estimates. With gradient g and
one-based iteration t, the update is

  m = b1*m + (1-b1)*g
  v = b2*v + (1-b2)* s              s = |m-g|^2  (AdaBelief)   |g|^2 (Adam)
  effLR = sqrt(1-b2^t)/(1-b1^t) * lr
  p += -effLR * m / (sqrt(v) + eps)
"""
import math
import torch


class _MomentOpt:
    belief = False  # subclass sets

    def __init__(self, params, beta1, beta2, eps):
        self.params = list(params)
        self.b1, self.b2, self.eps = beta1, beta2, eps
        self.m = [None] * len(self.params)
        self.v = [None] * len(self.params)

    @torch.no_grad()
    def step(self, t, lr):
        bc = math.sqrt(1.0 - self.b2 ** t) / (1.0 - self.b1 ** t)
        eff = bc * lr
        for i, p in enumerate(self.params):
            g = p.grad
            if g is None:
                continue
            if self.m[i] is None:
                self.m[i] = torch.zeros_like(p)
                self.v[i] = torch.zeros_like(p)
            m, v = self.m[i], self.v[i]
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            s = (m - g) ** 2 if self.belief else g * g
            v.mul_(self.b2).add_(s, alpha=1 - self.b2)
            p.add_(m / (v.sqrt() + self.eps), alpha=-eff)


class AdaBelief(_MomentOpt):
    belief = True


class Adam(_MomentOpt):
    belief = False


class TensorAdam:
    """Apply Adam to a translation tensor using an explicitly supplied gradient."""
    def __init__(self, beta1=0.9, beta2=0.999, eps=1e-15):
        self.b1, self.b2, self.eps = beta1, beta2, eps
        self.m = None
        self.v = None
        self.updates = 0

    @torch.no_grad()
    def step(self, p, g, lr):
        self.updates += 1
        t = self.updates
        if self.m is None:
            self.m = torch.zeros_like(p)
            self.v = torch.zeros_like(p)
        self.m.mul_(self.b1).add_(g, alpha=1 - self.b1)
        self.v.mul_(self.b2).add_(g * g, alpha=1 - self.b2)
        bc = math.sqrt(1.0 - self.b2 ** t) / (1.0 - self.b1 ** t)
        p.add_(self.m / (self.v.sqrt() + self.eps), alpha=-bc * lr)
        return p
