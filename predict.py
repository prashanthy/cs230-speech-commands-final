"""Classify a mono WAV using a saved experiment checkpoint."""

import argparse
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from math import gcd
from experiment import Frontend, Model, LABELS

p = argparse.ArgumentParser()
p.add_argument("wav")
p.add_argument("--checkpoint", required=True)
a = p.parse_args()
x, sr = sf.read(a.wav, dtype="float32")
if x.ndim == 2:
    x = x.mean(1)
if sr != 16000:
    d = gcd(sr, 16000)
    x = resample_poly(x, 16000 // d, sr // d)
x = np.pad(x[:16000], (0, max(0, 16000 - len(x))))
c = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
m = Model()
m.load_state_dict(c["state_dict"])
m.eval()
with torch.no_grad():
    z = Frontend()(torch.from_numpy(x).unsqueeze(0))
    prob = m((z - c["mean"]) / c["std"]).softmax(1)[0]
for i in prob.argsort(descending=True):
    print(f"{LABELS[i]}\t{prob[i]:.4f}")
