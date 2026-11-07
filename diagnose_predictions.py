"""Measure clean-to-noisy agreement and correction, without selecting models."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from experiment import Frontend, Model, SNRS, mix, NOISE, save

p = argparse.ArgumentParser()
p.add_argument("--data", type=Path, required=True)
p.add_argument("--results", type=Path, required=True)
a = p.parse_args()
torch.set_num_threads(4)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
x = torch.from_numpy(np.load(a.data/"test.npy"))
records = json.loads((a.results/"manifest.json").read_text())["test"]
y = torch.tensor([r["label"] for r in records])
noises = [torch.from_numpy(sf.read(a.data/"speech_commands_v0.02"/"_background_noise_"/f,dtype="float32")[0])
          for f in NOISE["test"]]
front = Frontend()
out = a.results/"prediction_diagnostics.json"
existing = json.loads(out.read_text()) if out.exists() else {}
models={}
for folder in sorted(a.results.glob("*_seed*")):
    if not (folder/"test.json").exists():
        continue
    cp = folder/"best.pt"
    sha = hashlib.sha256(cp.read_bytes()).hexdigest()
    if existing.get(folder.name,{}).get("checkpoint_sha256") == sha:
        continue
    c = torch.load(cp,map_location=device,weights_only=False)
    m = Model().to(device); m.load_state_dict(c["state_dict"]); m.eval()
    models[folder.name] = (m,c["mean"],c["std"])
    existing[folder.name] = {"checkpoint_sha256":sha,"conditions":{}}
if models:
    with torch.inference_mode():
        clean_logits={m:[] for m in models}
        for b in x.split(256):
            z=front(b)
            for name,(m,mean,std) in models.items():
                clean_logits[name].append(m(((z-mean)/std).to(device)).cpu())
        clean_logits={name:torch.cat(logits) for name,logits in clean_logits.items()}
        for snr in SNRS:
            g=torch.Generator().manual_seed(20261030)
            noisy_logits={m:[] for m in models}
            for b in x.split(256):
                z=front(mix(b,noises,torch.full((len(b),),float(snr)),g))
                for name,(m,mean,std) in models.items():
                    noisy_logits[name].append(m(((z-mean)/std).to(device)).cpu())
            for name,chunks in noisy_logits.items():
                p0=clean_logits[name].log_softmax(1)
                ps=torch.cat(chunks).log_softmax(1)
                orig_pred=p0.argmax(1); noisy_pred=ps.argmax(1)
                orig_ok=orig_pred==y; noisy_ok=noisy_pred==y
                expected=json.loads((a.results/name/"test.json").read_text())["test"]
                assert abs(orig_ok.double().mean().item()-expected["clean"]["accuracy"])<1e-12
                assert abs(noisy_ok.double().mean().item()-expected[str(snr)]["accuracy"])<1e-12
                existing[name]["conditions"][str(snr)]={
                    "accuracy":noisy_ok.double().mean().item(),
                    "agreement":(orig_pred==noisy_pred).double().mean().item(),
                    "mean_kl":(p0.exp()*(p0-ps)).sum(1).mean().item(),
                    "original_errors":int((~orig_ok).sum()),
                    "corrected_original_errors":int((~orig_ok & noisy_ok).sum()),
                    "new_errors":int((orig_ok & ~noisy_ok).sum()),
                }
            print(f"{snr} dB: independently verified {len(models)} checkpoints",flush=True)
save(existing,out)
