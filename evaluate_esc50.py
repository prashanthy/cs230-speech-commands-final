"""Evaluate saved checkpoints on deterministic, previously unseen ESC-50 noise."""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from experiment import Frontend, Model, SNRS, metrics, save

p = argparse.ArgumentParser()
p.add_argument("--data", type=Path, required=True)
p.add_argument("--noise", type=Path, required=True)
p.add_argument("--results", type=Path, required=True)
a = p.parse_args()
torch.set_num_threads(4)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
selection = json.loads((a.noise/"selection.json").read_text())
records = json.loads((a.results/"manifest.json").read_text())["test"]
y = np.array([r["label"] for r in records])
x = torch.from_numpy(np.load(a.data/"test.npy"))
assert len(y) == len(x)
speaker_prefixes = [Path(r["path"]).stem.split("_nohash_")[0] for r in records]
speaker_ids, speaker_index = np.unique(speaker_prefixes, return_inverse=True)
speaker_sizes = np.bincount(speaker_index)

front = Frontend()
out = a.results/"esc50_test.json"
previous = json.loads(out.read_text()) if out.exists() else {}
if previous:
    assert previous["selection"] == selection
all_results = previous.get("runs",{})
models = {}
for folder in sorted(a.results.glob("*_seed*")):
    if not (folder/"test.json").exists():
        continue
    checkpoint_file = folder/"best.pt"
    sha = hashlib.sha256(checkpoint_file.read_bytes()).hexdigest()
    if all_results.get(folder.name,{}).get("checkpoint_sha256") == sha and "speaker_correct_counts" in all_results[folder.name]:
        continue
    c = torch.load(checkpoint_file,map_location=device,weights_only=False)
    model = Model().to(device)
    model.load_state_dict(c["state_dict"])
    model.eval()
    models[folder.name] = (model,c["mean"],c["std"])
    all_results[folder.name] = {"checkpoint_sha256":sha,"categories":{},"speaker_correct_counts":{}}
for cat,entries in selection.items():
    if not models:
        break
    noises=[]; valid=[]
    for e in entries:
        path = a.noise/e["filename"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == e["sha256"]
        n,sr=sf.read(path,dtype="float32",always_2d=True)
        gcd=math.gcd(sr,16000)
        n=resample_poly(n.mean(axis=1),16000//gcd,sr//gcd)
        power=np.concatenate(([0.], np.cumsum(n.astype(np.float64)**2)))
        eligible=np.flatnonzero((power[16000:]-power[:-16000])/16000>1e-10)
        assert len(eligible)>0
        noises.append(torch.from_numpy(n.astype(np.float32)))
        valid.append(eligible)
    rng=np.random.default_rng(20261107)
    source=rng.integers(len(noises),size=len(x))
    start=[int(rng.choice(valid[i])) for i in source]
    predictions={m:{s:[] for s in SNRS} for m in models}
    with torch.inference_mode():
        for k in range(0,len(x),256):
            b=x[k:k+256]
            n=torch.stack([noises[source[i]][start[i]:start[i]+16000] for i in range(k,k+len(b))])
            amp=(b.square().mean(1)/n.square().mean(1)).sqrt()[:,None]
            for s in SNRS:
                z=front(b+n*amp*10**(-s/20)).to(device)
                for m,(model,mean,std) in models.items():
                    predictions[m][s].append(model((z-mean)/std).argmax(1).cpu().numpy())
    for m in models:
        predicted = {str(s):np.concatenate(predictions[m][s]) for s in SNRS}
        all_results[m]["categories"][cat] = {s:metrics(y,v) for s,v in predicted.items()}
        all_results[m]["speaker_correct_counts"][cat] = {
            s:np.bincount(speaker_index, weights=(v==y), minlength=len(speaker_ids)).astype(int).tolist()
            for s,v in predicted.items()
        }
    print(cat,"evaluated",len(models),"checkpoints",flush=True)
for m in models:
    v=all_results[m]
    v["mean_noisy_accuracy"]=float(np.mean([z["accuracy"] for c in v["categories"].values() for z in c.values()]))
    v["mean_noisy_macro_f1"]=float(np.mean([z["macro_f1"] for c in v["categories"].values() for z in c.values()]))
save({"selection":selection,"evaluation_seed":20261107,"speaker_ids":speaker_ids.tolist(),"speaker_sizes":speaker_sizes.tolist(),"runs":all_results},out)
print(json.dumps({m:r["mean_noisy_accuracy"] for m,r in all_results.items()},indent=2))
