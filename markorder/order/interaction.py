"""Compare image evidence with predicted residuals and correct the selected direction."""

import torch
from torch import nn

from .proposals import residual, signatures
from .traces import TraceNet, fields_signature, observations

K = 9
WIDTH = 873


class PairDecision(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.mlp = nn.Sequential(
            nn.Identity(),
            nn.Linear(WIDTH, 224),
            nn.LayerNorm(224),
            nn.SiLU(),
            nn.Identity(),
            nn.Linear(224, 112),
            nn.LayerNorm(112),
            nn.SiLU(),
            nn.Identity(),
        )
        self.out = nn.Linear(112, K * 6)

    def forward(self, x):
        z = self.mlp(((x - self.center) / self.scale).clamp(-4.0, 4.0))
        return self.out(z).view(-1, K, 6)


def outputs(logits):
    # credit, early/late fractions, early damage, direction and policy preference
    return torch.cat(
        [
            logits[..., :4].sigmoid(),
            logits[..., 4:5].tanh(),
            (logits[..., 5:6] / 3.0).tanh(),
        ],
        -1,
    )


VIEWS = {"color": 6759, "rawf": 6204, "spatial": 192, "signal": 4941, "xpos": 873}


class Contrast(nn.Module):
    def __init__(self, d):
        super().__init__()
        for key, shape in zip(
            ("mu", "sd", "w", "off", "signal", "noise", "q", "ref"),
            [(d,), (d,), (d, 45), (45,), (45,), (45,), (d, 45), (45,)],
        ):
            self.register_buffer(key, torch.zeros(shape))

    def forward(self, x):
        a = ((x - self.mu) / self.sd).clamp(-4.0, 4.0)
        z = a @ self.w - self.off
        affinity = a @ self.q - 0.5 * self.ref
        return z / self.signal, z / self.noise, affinity


def joint_signal(parts, ratio):
    # Match the context shared by the two orders, then compare signed responses.
    # Reversing both sides of any contrast leaves their agreement unchanged.
    (c, sc, bc), (f, sf, bf), (t, st, bt), (p, _, bp), (x, _, bx) = parts
    context = 0.24 * bp + 0.24 * bx + 0.20 * bf + 0.20 * bt + 0.12 * bc
    # Each of the 45 method pairs contributes in proportion to its context match.
    support = torch.softmax(context / 4.0, 1)
    direct = c * ratio[0] + f * ratio[1] + t * ratio[2]
    standard = sc * ratio[0] + sf * ratio[1] + st * ratio[2]
    cue = (1.0 - ratio[3]) * direct + ratio[3] * standard * 0.38
    previous = 0.85 * p + 0.15 * x
    agreement = (support * cue.clamp(-4.0, 4.0) * (previous / 0.16).tanh()).sum(1)
    return agreement


class Interaction(nn.Module):
    def __init__(self):
        super().__init__()
        self.trace = TraceNet()
        self.views = nn.ModuleDict({name: Contrast(d) for name, d in VIEWS.items()})
        self.pair_est = nn.ModuleList([PairDecision() for _ in range(5)])
        for key, shape in {
            "correction": (6,),
            "threshold": (),
            "mix_ratio": (4,),
            "directions": (K, 6),
            "weights_pair": (6,),
            "bias_pair": (K,),
            "risk_pair": (),
        }.items():
            self.register_buffer(key, torch.empty(shape))

    def forward(self, y, c, d, f, terms, x):
        """Select one of nine shared directions and check the five observation views."""
        preds = torch.stack([outputs(net(x)) for net in self.pair_est])
        util = (preds * self.weights_pair).sum(3)
        val = (
            util.mean(0) - self.risk_pair * util.std(0, unbiased=False) + self.bias_pair
        )
        act = val.argmax(1)
        initial = self.directions.index_select(0, act)
        trace = self.trace(y)
        obs = (observations(y), f, trace, fields_signature(terms, initial), x)
        views = [net(v) for net, v in zip(self.views.values(), obs)]
        agreement = joint_signal(views, self.mix_ratio)
        # A negative agreement below the threshold switches the residual assignment.
        flip = agreement < self.threshold
        fallback = torch.where((act >= 7)[:, None], self.directions[0], self.correction)
        w = torch.where(flip[:, None], fallback, initial)
        old = residual(terms, w)
        # The last two directions already swap the early and late roles.
        reverse = (act >= 7) ^ flip
        mask = reverse[:, None, None, None]
        better = 0.65 * terms[1] + 0.35 * terms[3]
        other = 0.68 * terms[2] + 0.32 * terms[4]
        early = torch.where(mask, 0.65 * better + 0.35 * terms[0], other)
        late = torch.where(mask, other, better)
        s = signatures([old, early, late, c.float(), d.float()])
        risk = torch.cat(
            (preds.mean(0).flatten(1), preds.std(0, unbiased=False).flatten(1), val), 1
        )
        attrs = torch.cat(
            (
                x,
                trace,
                s,
                risk,
                w,
                reverse[:, None].float(),
                flip[:, None].float(),
                agreement[:, None],
            ),
            1,
        )
        return (old, early, late, c.float()), attrs
