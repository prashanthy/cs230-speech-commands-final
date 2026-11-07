"""Numerical checks of the SNR mixer, feature shapes, and consistency loss."""

import torch
from experiment import Frontend, Model, mix
from torch.nn import functional as F

torch.set_num_threads(2)
g = torch.Generator().manual_seed(7)
x = torch.randn(4, 16000, generator=g)
n = [torch.randn(48000, generator=g)]
s = torch.tensor([-5.0, 0, 10, 20])
y = mix(x, n, s, g)
measured = 10 * torch.log10(x.square().mean(1) / (y - x).square().mean(1))
assert torch.allclose(measured, s, atol=1e-4), (measured, s)
z = Frontend()(x)
assert z.shape == (4, 1, 40, 97), z.shape
m = Model()
logits = m(z)
assert logits.shape == (4, 10)
p = torch.softmax(logits.detach(), 1)
kl = F.kl_div(F.log_softmax(logits, 1), p, reduction="none").sum(1)
assert kl.abs().max() < 1e-6
noisy = torch.randn(4, 10, requires_grad=True)
clean = torch.randn(4, 10, requires_grad=True)
F.kl_div(
    F.log_softmax(noisy, 1), F.softmax(clean.detach(), 1), reduction="batchmean"
).backward()
assert clean.grad is None and noisy.grad is not None
print(
    "PASS: requested waveform SNR, feature/model shapes, identity KL, detached teacher."
)

# Verify the configured schedules differ and the matched control is constant.
from experiment import consistency_weight
levels = torch.tensor([-5., 0., 5., 7.5, 20.])
expected = {
    "augmentation": [0., 0., 0., 0., 0.],
    "fixed": [1., 1., 1., 1., 1.],
    "matched": [.5, .5, .5, .5, .5],
    "adaptive": [0., .2, .4, .5, 1.],
    "threshold": [0., 0., 1., 1., 1.],
}
for method, weights in expected.items():
    torch.testing.assert_close(consistency_weight(method, levels), torch.tensor(weights))
print("PASS: all five consistency weight schedules")
