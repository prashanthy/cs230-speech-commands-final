"""Reproducible Speech Commands v2 noise-consistency experiment; see README.md."""

import argparse, hashlib, json, random, time, tarfile
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

LABELS = "yes no up down left right on off stop go".split()
NOISE = {
    "train": [
        "doing_the_dishes.wav",
        "dude_miaowing.wav",
        "exercise_bike.wav",
        "running_tap.wav",
    ],
    "validation": ["white_noise.wav"],
    "test": ["pink_noise.wav"],
}
SNRS = [0, 5, 10, 20]


def save(obj, p):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, indent=2))


def prepare(data, out):
    archive = data / "speech_commands_v0.02.tar.gz"
    sha = (
        hashlib.file_digest(open(archive, "rb"), "sha256").hexdigest()
        if hasattr(hashlib, "file_digest")
        else None
    )
    if sha is None:
        h = hashlib.sha256()
        with open(archive, "rb") as f:
            for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(b)
        sha = h.hexdigest()
    assert (
        sha == "af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58"
    ), sha
    root = data / "speech_commands_v0.02"
    root.mkdir(exist_ok=True)
    with tarfile.open(archive) as t:
        for m in t:
            name = m.name.removeprefix("./")
            if name.split("/")[0] in LABELS + ["_background_noise_"] or name in [
                "validation_list.txt",
                "testing_list.txt",
                "LICENSE",
                "README.md",
            ]:
                if ".." in Path(name).parts or m.issym() or m.islnk():
                    raise ValueError(name)
                t.extract(m, root)
    val = set((root / "validation_list.txt").read_text().splitlines())
    test = set((root / "testing_list.txt").read_text().splitlines())
    records = {s: [] for s in ["train", "validation", "test"]}
    speakers = {s: set() for s in records}
    counts = {}
    for label in LABELS:
        for p in sorted((root / label).glob("*.wav")):
            rel = p.relative_to(root).as_posix()
            s = "validation" if rel in val else "test" if rel in test else "train"
            records[s].append({"path": rel, "label": LABELS.index(label)})
            speakers[s].add(p.stem.split("_nohash_")[0])
    overlap = {
        a + "_" + b: len(speakers[a] & speakers[b])
        for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]
    }
    assert not any(overlap.values()), overlap
    for s, rs in records.items():
        waves = np.zeros((len(rs), 16000), np.float32)
        for i, r in enumerate(rs):
            x, sr = sf.read(root / r["path"], dtype="float32")
            assert sr == 16000 and x.ndim == 1
            waves[i, : min(len(x), 16000)] = x[:16000]
        np.save(data / (s + ".npy"), waves)
        counts[s] = {l: sum(r["label"] == i for r in rs) for i, l in enumerate(LABELS)}
    save(records, out / "manifest.json")
    save(
        {
            "sha256": sha,
            "counts": counts,
            "speakers": {s: len(v) for s, v in speakers.items()},
            "speaker_overlap": overlap,
            "noise_split": NOISE,
            "labels": LABELS,
        },
        out / "audit.json",
    )
    print(
        json.dumps(
            {
                "counts": {s: len(rs) for s, rs in records.items()},
                "speaker_overlap": overlap,
            }
        ),
        flush=True,
    )


class Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(480))
        # HTK mel scale, 40 triangular filters, 20--7600 Hz.
        hz = lambda m: 700 * (10 ** (m / 2595) - 1)
        edges = hz(
            torch.linspace(
                2595 * np.log10(1 + 20 / 700), 2595 * np.log10(1 + 7600 / 700), 42
            )
        )
        f = torch.linspace(0, 8000, 257)
        bank = torch.minimum(
            (f[None, :] - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None]),
            (edges[2:, None] - f[None, :]) / (edges[2:, None] - edges[1:-1, None]),
        ).clamp(min=0)
        self.register_buffer("mel", bank)

    def forward(self, x):
        # STFT on CPU: MPS complex operations are not required.
        z = (
            torch.stft(
                x,
                n_fft=512,
                hop_length=160,
                win_length=480,
                window=self.window,
                center=False,
                return_complex=True,
            )
            .abs()
            .square()
        )
        return (torch.matmul(self.mel, z).clamp(min=1e-10).log()).unsqueeze(1)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [
            nn.Conv2d(1, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        ]
        for stride in [1, 2, 1]:
            layers += [
                nn.Conv2d(32, 32, 3, stride=stride, padding=1, groups=32, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.Conv2d(32, 32, 1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(),
            ]
        self.net = nn.Sequential(*layers)
        self.fc = nn.Linear(32, 10)

    def forward(self, x):
        return self.fc(self.net(x).mean((2, 3)))


def mix(x, noises, snr, g):
    inds = torch.randint(len(noises), (len(x),), generator=g)
    # Draw recording IDs first, then offsets, to keep identical RNG order across methods.
    crops = []
    for k in inds:
        recording = noises[int(k)]
        offset = int(torch.randint(len(recording) - 16000 + 1, (1,), generator=g))
        crops.append(recording[offset : offset + 16000])
    n = torch.stack(crops)
    scale = (
        x.square().mean(1).clamp(min=1e-12) / n.square().mean(1).clamp(min=1e-12)
    ).sqrt() * 10 ** (-snr / 20)
    return x + scale[:, None] * n  # no clipping: clipping would change prescribed SNR


def consistency_weight(method, snr):
    """Return the per-example KL coefficient before global lambda scaling."""
    if method == "augmentation":
        return torch.zeros_like(snr)
    if method == "fixed":
        return torch.ones_like(snr)
    if method == "matched":
        return torch.full_like(snr, 0.5)
    if method == "adaptive":
        return ((snr + 5) / 25).clamp(0, 1)
    if method == "threshold":
        return (snr >= 5).float()
    raise ValueError(f"Unknown consistency method: {method}")


def metrics(y, p):
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(
            f1_score(y, p, labels=list(range(10)), average="macro", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(y, p, labels=list(range(10))).tolist(),
    }


def run(a):
    torch.set_num_threads(a.threads)
    data = Path(a.data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not set(a.methods.split(",")) <= {
        "augmentation",
        "fixed",
        "adaptive",
        "threshold",
        "matched",
    }:
        raise ValueError("Unknown method")
    if a.epochs < 1 or a.batch < 1:
        raise ValueError("Epochs and batch size must be positive")
    if a.prepare:
        prepare(data, out)
        return
    manifest = json.loads((out / "manifest.json").read_text())
    waves = {s: torch.from_numpy(np.load(data / (s + ".npy"))) for s in manifest}
    ys = {s: torch.tensor([r["label"] for r in rs]) for s, rs in manifest.items()}
    noises = {
        s: [
            torch.from_numpy(
                sf.read(
                    data / "speech_commands_v0.02" / "_background_noise_" / p,
                    dtype="float32",
                )[0]
            )
            for p in ps
        ]
        for s, ps in NOISE.items()
    }
    front = Frontend()
    device = torch.device(
        "mps" if torch.backends.mps.is_available() and not a.cpu else "cpu"
    )

    def feats(x):
        return front(x)

    # Fit scalar normalization only to unaugmented training features.
    total = total2 = cnt = 0
    for x in waves["train"].split(256):
        z = feats(x)
        total += z.double().sum().item()
        total2 += z.double().square().sum().item()
        cnt += z.numel()
    mu = total / cnt
    sd = (total2 / cnt - mu * mu) ** 0.5

    def norm(x):
        return ((x - mu) / sd).to(device)

    # Frozen validation corruptions, identical for all methods/epochs. No test until selected checkpoint.
    def cache(s):
        result = {"clean": []}
        g = torch.Generator().manual_seed(20261030)
        for x in waves[s].split(256):
            result["clean"].append(feats(x))
        for snr in SNRS:
            g.manual_seed(20261030)  # same crop per utterance across SNRs
            result[str(snr)] = [
                feats(mix(x, noises[s], torch.full((len(x),), float(snr)), g))
                for x in waves[s].split(256)
            ]
        return {k: torch.cat(v) for k, v in result.items()}

    valid = cache("validation")

    @torch.no_grad()
    def evaluate(model, features, s):
        model.eval()
        ans = {}
        for cond, z in features.items():
            pred = torch.cat(
                [model(norm(b)).argmax(1).cpu() for b in z.split(256)]
            ).numpy()
            ans[cond] = metrics(ys[s].numpy(), pred)
        ans["mean_noisy_accuracy"] = float(
            np.mean([ans[str(v)]["accuracy"] for v in SNRS])
        )
        ans["mean_noisy_macro_f1"] = float(
            np.mean([ans[str(v)]["macro_f1"] for v in SNRS])
        )
        return ans

    save(
        {
            "args": vars(a),
            "device": str(device),
            "torch": torch.__version__,
            "mean": mu,
            "std": sd,
            "parameters": sum(p.numel() for p in Model().parameters()),
        },
        out / "config.json",
    )
    for method in a.methods.split(","):
        path = out / f"{method}_seed{a.seed}"
        path.mkdir(exist_ok=True)
        if (path / "test.json").exists():
            continue
        save(
            {
                "args": vars(a),
                "method": method,
                "device": str(device),
                "torch": torch.__version__,
                "mean": mu,
                "std": sd,
            },
            path / "config.json",
        )
        torch.manual_seed(a.seed)
        np.random.seed(a.seed)
        random.seed(a.seed)
        model = Model().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0001)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
        best = -1
        history = []
        start = time.time()
        for epoch in range(a.epochs):
            model.train()
            g = torch.Generator().manual_seed(a.seed * 10000 + epoch)
            order = torch.randperm(len(ys["train"]), generator=g)
            loss_sum = 0
            for ids in order.split(a.batch):
                x = waves["train"][ids]
                y = ys["train"][ids].to(device)
                snr = torch.rand(len(x), generator=g) * 25 - 5
                xn = mix(x, noises["train"], snr, g)
                z = norm(torch.cat([feats(x), feats(xn)]))
                logits = model(z)
                clean, noisy = logits.chunk(2)
                ce = (F.cross_entropy(clean, y) + F.cross_entropy(noisy, y)) / 2
                kl = F.kl_div(
                    F.log_softmax(noisy, 1),
                    F.softmax(clean.detach(), 1),
                    reduction="none",
                ).sum(1)
                weight = consistency_weight(method, snr)
                loss = ce + a.lam * (weight.to(device) * kl).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                loss_sum += loss.item() * len(ids)
            sched.step()
            ev = evaluate(model, valid, "validation")
            score = ev["mean_noisy_accuracy"]
            row = {
                "epoch": epoch + 1,
                "loss": loss_sum / len(order),
                "validation": ev,
                "elapsed_seconds": time.time() - start,
            }
            history.append(row)
            save(history, path / "history.json")
            if score > best:
                best = score
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "epoch": epoch + 1,
                        "validation": ev,
                        "mean": mu,
                        "std": sd,
                    },
                    path / "best.pt",
                )
            print(
                json.dumps(
                    {
                        "method": method,
                        "seed": a.seed,
                        "epoch": epoch + 1,
                        "loss": row["loss"],
                        "clean": ev["clean"]["accuracy"],
                        "noisy": score,
                        "seconds": row["elapsed_seconds"],
                    }
                ),
                flush=True,
            )
        checkpoint = torch.load(
            path / "best.pt", map_location=device, weights_only=False
        )
        model.load_state_dict(checkpoint["state_dict"])
        test = cache("test")
        ev = evaluate(model, test, "test")
        save(
            {
                "selected_epoch": checkpoint["epoch"],
                "validation": checkpoint["validation"],
                "test": ev,
            },
            path / "test.json",
        )
        del test
        print(
            "TEST",
            method,
            json.dumps({k: v for k, v in ev.items() if k.startswith("mean")}),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="work/data")
    p.add_argument("--out", default="outputs/speech_project/results")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lam", type=float, default=1)
    p.add_argument("--methods", default="augmentation,fixed,adaptive")
    p.add_argument("--cpu", action="store_true")
    run(p.parse_args())
