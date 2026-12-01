"""Paired test predictions and speaker-clustered uncertainty; no model tuning."""

import argparse, json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from experiment import Frontend, Model, mix, NOISE, SNRS, save

p = argparse.ArgumentParser()
p.add_argument("--data", default="work/data")
p.add_argument("--out", default="outputs/speech_project/results")
a = p.parse_args()
torch.set_num_threads(6)
data = Path(a.data)
out = Path(a.out)
manifest = json.loads((out / "manifest.json").read_text())["test"]
x = torch.from_numpy(np.load(data / "test.npy"))
y = np.array([r["label"] for r in manifest])
speakers = np.array([r["path"].split("/")[1].split("_nohash_")[0] for r in manifest])
unique = np.unique(speakers)
groups = [np.flatnonzero(speakers == s) for s in unique]
noises = [
    torch.from_numpy(
        sf.read(
            data / "speech_commands_v0.02" / "_background_noise_" / n, dtype="float32"
        )[0]
    )
    for n in NOISE["test"]
]
front = Frontend()
features = {"clean": torch.cat([front(z) for z in x.split(256)])}
for s in SNRS:
    g = torch.Generator().manual_seed(20261030)
    features[str(s)] = torch.cat(
        [
            front(mix(z, noises, torch.full((len(z),), float(s)), g))
            for z in x.split(256)
        ]
    )
models = {}
correct = {}
for method in ["augmentation", "fixed", "adaptive"]:
    c = torch.load(
        out / f"{method}_seed0/best.pt", map_location="cpu", weights_only=False
    )
    m = Model()
    m.load_state_dict(c["state_dict"])
    m.eval()
    pred = {}
    with torch.no_grad():
        for cond, z in features.items():
            pred[cond] = torch.cat(
                [m((b - c["mean"]) / c["std"]).argmax(1) for b in z.split(256)]
            ).numpy()
    np.savez_compressed(
        out / f"{method}_seed0/test_predictions.npz",
        labels=y,
        paths=np.array([r["path"] for r in manifest]),
        **pred,
    )
    # Verify that regenerated predictions exactly reproduce the reported metrics.
    reported = json.loads((out / f"{method}_seed0/test.json").read_text())["test"]
    for cond, pr in pred.items():
        assert abs((pr == y).mean() - reported[cond]["accuracy"]) < 1e-12, (
            method,
            cond,
        )
    correct[method] = np.stack([pred[str(s)] == y for s in SNRS])
result = {
    "resamples": 5000,
    "clusters": len(groups),
    "unit": "speaker prefix",
    "scope": "conditional on seed 0, fixed test utterances/SNRs, and one pink-noise recording; does not measure noise-source or training-seed variability",
    "comparisons": {},
}
for base in ["augmentation", "fixed"]:
    diff = correct["adaptive"].astype(float) - correct[base].astype(float)
    sums = np.array([diff[:, ids].sum() for ids in groups])
    counts = np.array([4 * len(ids) for ids in groups])
    rng = np.random.default_rng(20261030)
    sample = rng.integers(len(groups), size=(5000, len(groups)))
    draw = sums[sample].sum(1) / counts[sample].sum(1)
    result["comparisons"]["adaptive_minus_" + base] = {
        "difference_percentage_points": float(diff.mean() * 100),
        "speaker_bootstrap_95_percentile_interval_pp": (
            np.quantile(draw, [0.025, 0.975]) * 100
        ).tolist(),
    }
save(result, out / "paired_analysis.json")
print(json.dumps(result, indent=2))
