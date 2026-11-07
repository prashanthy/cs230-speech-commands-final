"""Verify completed runs and produce the final report's tables and figures."""
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

root = Path(__file__).resolve().parent
results = root / "results"
tex = Path(sys.argv[1])
names = dict(augmentation="Augmentation", fixed="Fixed (1.0)", adaptive="Continuous",
             matched="Matched (0.5)", threshold="Threshold")
snrs = [0, 5, 10, 20]
audit = json.loads((results / "audit.json").read_text())
labels = audit["labels"]
assert not any(audit["speaker_overlap"].values())
runs = {m: {} for m in names}
histories = {}
rows = []
for m in names:
    for p in sorted(results.glob(f"{m}_seed*/test.json")):
        seed = int(p.parent.name.split("seed")[-1])
        r = json.loads(p.read_text())
        history = json.loads((p.parent / "history.json").read_text())
        assert len(history) == 20
        assert r["selected_epoch"] == max(history, key=lambda e:e["validation"]["mean_noisy_accuracy"])["epoch"]
        assert r["validation"] == history[r["selected_epoch"]-1]["validation"]
        histories[m, seed] = history
        for split in ["validation","test"]:
            expected = [audit["counts"][split][label] for label in labels]
            scores = r[split]
            for condition in ["clean",*map(str,snrs)]:
                v = scores[condition]
                cm = np.array(v["confusion_matrix"])
                assert list(cm.sum(1)) == expected
                assert abs(cm.trace()/cm.sum() - v["accuracy"]) < 1e-12
                d = cm.sum(0)+cm.sum(1)
                assert abs(np.divide(2*cm.diagonal(),d,out=np.zeros(10),where=d>0).mean()-v["macro_f1"]) < 1e-12
            for metric in ["accuracy","macro_f1"]:
                assert abs(np.mean([scores[str(s)][metric] for s in snrs]) - scores["mean_noisy_"+metric]) < 1e-12
        t = r["test"]
        runs[m][seed] = t
        rows.append(dict(method=m, seed=seed, epoch=r["selected_epoch"], val_noisy=r["validation"]["mean_noisy_accuracy"],
            original=t["clean"]["accuracy"], **{f"snr_{s}":t[str(s)]["accuracy"] for s in snrs},
            noisy=t["mean_noisy_accuracy"], macro_f1=t["mean_noisy_macro_f1"]))
assert all(runs[m] for m in names), {m:len(v) for m,v in runs.items()}
with (root/"final_metrics.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)

def vals(m, seeds, cond=None, metric="accuracy"):
    return 100*np.array([runs[m][s]["mean_noisy_"+metric] if cond is None else runs[m][s][str(cond)][metric] for s in seeds])
def fmt(x):
    return f"{x.mean():.2f}" + (rf" $\pm$ {x.std(ddof=1):.2f}" if len(x)>1 else "")
def table(header, rows, caption, label):
    cols = header.count("&")
    return (r"\begin{table}[!ht]\centering"+"\n"+r"\begin{tabular}{l"+"r"*cols+"}\n"+
            r"\toprule"+" "+header+r" \\"+"\n"+r"\midrule"+"\n"+
            "\n".join(" & ".join(map(str,row))+r" \\" for row in rows)+"\n"+
            r"\bottomrule\end{tabular}"+"\n"+rf"\caption{{{caption}}}\label{{{label}}}"+"\n"+r"\end{table}"+"\n")
def put(name,s):
    (tex/(name+".tex")).write_text(s+"\n")

core = ["augmentation","fixed","adaptive"]
shared = sorted(set.intersection(*(set(runs[m]) for m in core)))
all_shared = sorted(set.intersection(*(set(runs[m]) for m in names)))
grouped = [(m, sorted(runs[m])) for m in names] if len(all_shared)==len(shared) else [(m,shared) for m in core]+[(m,all_shared) for m in names]
mean = {m:vals(m,shared).mean() for m in core}
best = max(mean,key=mean.get)
n = len(shared)
a = vals("adaptive",shared)
b = vals("augmentation",shared)
diff = a-b
clean = vals("adaptive",shared,"clean")-vals("augmentation",shared,"clean")
matchdiff = vals("adaptive",all_shared)-vals("matched",all_shared)
tdiff = vals("adaptive",all_shared)-vals("threshold",all_shared)
lowest = (vals("adaptive",shared,0)-vals("augmentation",shared,0)).mean()
highest = (vals("adaptive",shared,20)-vals("augmentation",shared,20)).mean()
put("abstract_result",fr"Across {n} matched seeds, continuous weighting reaches {a.mean():.2f}\% mean accuracy on held-out pink-noise mixtures, versus {b.mean():.2f}\% for augmentation alone. The difference is {diff.mean():+.2f} percentage points; continuous weighting changes original-audio accuracy by {clean.mean():+.2f} points.")
tabledata = [(names[m],len(seeds),fmt(vals(m,seeds,"clean")),fmt(vals(m,seeds)),fmt(vals(m,seeds,metric="macro_f1"))) for m,seeds in grouped]
caption = "Held-out test scores in percent, mean and sample standard deviation across seeds (no deviation for one seed). Noisy scores average 0, 5, 10, and 20 dB."
if len(all_shared)!=n:
    caption += " The first three rows use all common seeds for the milestone methods; the final five rows use only the seeds shared by all five methods."
main=table("Method & Seeds & Original acc. & Noisy acc. & Noisy macro-F1",tabledata,caption,"tab:main")
wins = int((diff>0).sum())
main += fr"""
\textbf{{Aggregate comparison.}} Table~\ref{{tab:main}} shows that {names[best].lower()} has the highest mean noisy accuracy among the three original methods. Continuous weighting beats augmentation on {wins} of {n} paired seeds; the mean change is {diff.mean():+.2f} percentage points and original accuracy changes by {clean.mean():+.2f} points. The seedwise noisy differences are {', '.join(f'{d:+.2f}' for d in diff)} points. This small seed set is descriptive, and all seeds reuse the same test speech and noise. The original project target was a two-point noisy improvement with at most one point of original-audio loss.
 
\textbf{{Weight controls.}} On the {len(all_shared)} seeds shared by all five methods, continuous weighting changes mean noisy accuracy by {matchdiff.mean():+.2f} points versus the matched constant and {tdiff.mean():+.2f} versus the threshold. The matched constant comparison tests whether the schedule adds value at the same expected coefficient. It does not equate the gradients, and the threshold comparison is not weight matched. These controls were designed after the milestone; they should be replicated on fresh noise before using them to choose an objective.

\textbf{{Performance by SNR.}} Figure~\ref{{fig:snr}} separates the four test conditions. Compared with augmentation, continuous weighting changes accuracy by {lowest:+.2f} points at 0 dB and {highest:+.2f} at 20 dB. An overall mean can hide such condition-specific changes. The four conditions share utterances and crop locations, so they are not independent samples.
\begin{{figure}}[!ht]\centering
\includegraphics[width=.91\linewidth]{{snr_accuracy.pdf}}
\caption{{Test accuracy by SNR for the original three methods, averaged over the same {n} seeds. Each point uses the same 4,074 speech clips and held-out pink-noise source.}}
\label{{fig:snr}}
\end{{figure}}
"""
# Pool confusion counts across shared seeds for the original baseline and proposed objective.
def cm(m,s):
    return np.sum([np.array(runs[m][i][str(s)]["confusion_matrix"]) for i in shared],axis=0)
base_cm=cm("augmentation",0)
adapt_cm=cm("adaptive",0)
off=adapt_cm.copy();np.fill_diagonal(off,0)
i,j=np.unravel_index(off.argmax(),off.shape)
base_pct=100*base_cm[i,j]/base_cm[i].sum()
adapt_pct=100*adapt_cm[i,j]/adapt_cm[i].sum()
main += fr"""
\textbf{{Error analysis.}} At 0 dB, the largest directed off-diagonal error for continuous weighting is \emph{{{labels[i]}}} predicted as \emph{{{labels[j]}}}: {adapt_pct:.1f}\% of examples from that true class across seeds, versus {base_pct:.1f}\% under augmentation. Short commands can share acoustic cues, but the confusion counts alone do not identify which cues are lost. The appendix includes the class recalls and validation learning curves. Validation was used to choose checkpoints; test curves by epoch were not used.

\textbf{{Limits.}} The primary test contains one generated pink-noise recording. Neither the pink-noise benchmark nor the additive environmental mixtures establish robustness to competing speech, reverberation, or new microphones. The original-view prediction is not guaranteed to be correct, and the loss does not account for target confidence. The small network and fixed training budget leave open whether other architectures or schedules benefit. This experiment tests a particular SNR rule and benchmark.
"""

esc = json.loads((results/"esc50_test.json").read_text())
esc_names = list(esc["selection"])
assert len(esc_names) == 6
assert len({e["freesound_id"] for entries in esc["selection"].values() for e in entries}) == 12
for r in rows:
    m, seed = r["method"], r["seed"]
    key = f"{m}_seed{seed}"
    scores = esc["runs"][key]
    assert scores["checkpoint_sha256"] == hashlib.sha256((results/key/"best.pt").read_bytes()).hexdigest()
    assert list(scores["categories"]) == esc_names
    a_snr=[]
    for category in scores["categories"].values():
        assert list(category) == list(map(str,snrs))
        for value in category.values():
            cm_external = np.asarray(value["confusion_matrix"])
            assert list(cm_external.sum(1)) == [audit["counts"]["test"][label] for label in labels]
            assert abs(cm_external.trace()/cm_external.sum() - value["accuracy"]) < 1e-12
            a_snr.append(value["accuracy"])
    assert abs(np.mean(a_snr)-scores["mean_noisy_accuracy"])<1e-12
def esc_vals(m, seeds, cat=None):
    def score(seed):
        r=esc["runs"][f"{m}_seed{seed}"]
        return r["mean_noisy_accuracy"] if cat is None else np.mean([c["accuracy"] for c in r["categories"][cat].values()])
    return 100*np.array([score(seed) for seed in seeds])
esc_diff=esc_vals("adaptive",shared)-esc_vals("augmentation",shared)
category_diff={cat:(esc_vals("adaptive",shared,cat)-esc_vals("augmentation",shared,cat)).mean() for cat in esc_names}
catmin=min(category_diff,key=category_diff.get)
catmax=max(category_diff,key=category_diff.get)
pretty=lambda cat:cat.replace("_"," ")
main += fr"""
\textbf{{Environmental noise.}} On ESC-50 mixtures, the same frozen continuous checkpoints average {esc_vals("adaptive",shared).mean():.2f}\% accuracy, versus {esc_vals("augmentation",shared).mean():.2f}\% for augmentation ({esc_diff.mean():+.2f} points). The metric gives each category and SNR equal weight. The differences range from {category_diff[catmin]:+.2f} points for {pretty(catmin)} to {category_diff[catmax]:+.2f} for {pretty(catmax)}. The complete comparison is in Table~\ref{{tab:esc}}. This tests new noise recordings, while sharing the original speech and relying on artificial additive mixtures. Two recordings per category are too few to generalize to the broader category.
"""
put("results_body",main)
put("conclusion_result",fr"Continuous SNR weighting achieved {a.mean():.2f}\% mean noisy accuracy against {b.mean():.2f}\% for augmentation under matched budgets, a {diff.mean():+.2f}-point difference. The aggregate comparison does not establish a general robustness advantage for SNR weighting. The useful outcome is a controlled comparison against both plain augmentation and a constant penalty with matched expected weight.")
app=table("Method & Seed & Epoch & Original & 0 dB & 5 dB & 10 dB & 20 dB",[
    (names[r["method"]],r["seed"],r["epoch"],*(f"{100*r[k]:.2f}" for k in ["original",*(f"snr_{s}" for s in snrs)])) for r in rows
],"Per-run test accuracies (percent) and validation-selected epoch.","tab:detail")
app+=table("True command & Augmentation & Continuous",[
    (label,f"{100*base_cm[i,i]/base_cm[i].sum():.1f}",f"{100*adapt_cm[i,i]/adapt_cm[i].sum():.1f}") for i,label in enumerate(labels)
],"Per-class recall at 0 dB, pooled over the common seeds (percent).","tab:recall")

app+=table("ESC-50 category & Augmentation & Fixed & Continuous",[
    (pretty(cat),*(fmt(esc_vals(m,shared,cat)) for m in core)) for cat in esc_names
],"Mean test accuracy and sample standard deviation across common seeds (percent), averaging the four SNRs within each category.","tab:esc")
p=json.loads((results/"paired_analysis.json").read_text())["comparisons"]["adaptive_minus_augmentation"]
lo,hi=p["speaker_bootstrap_95_percentile_interval_pp"]
app += fr"""For milestone seed 0, 5,000 paired bootstrap draws resampling the 239 test speaker prefixes give a 95\% percentile interval of [{lo:+.2f}, {hi:+.2f}] points for continuous minus augmentation noisy accuracy. This is conditional on one training seed and pink-noise source, not an interval for cross-seed or cross-noise performance.
\begin{{figure}}[!ht]\centering
\includegraphics[width=.90\linewidth]{{validation_curves.pdf}}
\caption{{Mean noisy validation accuracy over epochs for the three original objectives. The plotted lines average the same {n} seeds; the selected checkpoint is determined independently per run.}}
\end{{figure}}
"""
put("appendix_results",app)

plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
colors=["#1769a8","#a04b17","#22815b"]
fig,ax=plt.subplots(figsize=(6.1,2.65))
for m,marker,color in zip(core,["o","s","^"],colors):
    ax.plot(snrs,[vals(m,shared,s).mean() for s in snrs],marker=marker,color=color,label=names[m])
ax.set(xlabel="Test SNR (dB)",ylabel="Accuracy (%)",xticks=snrs)
ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=8)
fig.tight_layout();fig.savefig(tex/"snr_accuracy.pdf");plt.close(fig)
fig,ax=plt.subplots(figsize=(6.1,2.65))
for m,color in zip(core,colors):
    scores=np.array([[e["validation"]["mean_noisy_accuracy"]*100 for e in histories[m,s]] for s in shared])
    ax.plot(range(1,21),scores.mean(0),color=color,label=names[m])
ax.set(xlabel="Epoch",ylabel="Noisy validation accuracy (%)",xticks=[1,5,10,15,20])
ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=8)
fig.tight_layout();fig.savefig(tex/"validation_curves.pdf");plt.close(fig)
print(json.dumps({"verified_runs":len(rows),"core_seeds":shared,"five_method_seeds":all_shared,"continuous":a.mean(),"augmentation":b.mean(),"difference":diff.mean(),"matched_difference":matchdiff.mean()},indent=2))
