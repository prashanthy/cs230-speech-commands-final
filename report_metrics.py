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
    return (r"\begin{table}[H]\centering"+"\n"+r"\begin{tabular}{l"+"r"*cols+"}\n"+
            r"\toprule"+" "+header+r" \\"+"\n"+r"\midrule"+"\n"+
            "\n".join(" & ".join(map(str,row))+r" \\" for row in rows)+"\n"+
            r"\bottomrule\end{tabular}"+"\n"+rf"\caption{{{caption}}}\label{{{label}}}"+"\n"+r"\end{table}"+"\n")
def put(name,s):
    (tex/(name+".tex")).write_text(s+"\n")

core = ["augmentation","fixed","adaptive"]
shared = sorted(set.intersection(*(set(runs[m]) for m in core)))
all_shared = sorted(set.intersection(*(set(runs[m]) for m in names)))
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

tabledata = [(names[m],fmt(vals(m,shared,"clean")),fmt(vals(m,shared)),fmt(vals(m,shared,metric="macro_f1"))) for m in core]
main=table("Method & Original acc. & Pink-noise acc. & Pink-noise macro-F1",tabledata,
           f"Held-out test scores (percent) across {n} common seeds. Entries show mean and sample standard deviation when multiple seeds are available; noisy scores average 0, 5, 10, and 20 dB.","tab:main")
wins = int((diff>0).sum())
stronger_baseline=max(["augmentation","fixed"],key=mean.get)
pink_target_delta=mean["adaptive"]-mean[stronger_baseline]
orig_target_delta=(vals("adaptive",shared,"clean")-vals(stronger_baseline,shared,"clean")).mean()
target_result="met" if pink_target_delta>=2 and orig_target_delta>=-1 else "did not meet"

main += fr"""
\textbf{{Aggregate comparison.}} Table~\ref{{tab:main}} shows that {names[best].lower()} has the highest mean noisy accuracy among the three original methods. Continuous weighting beats augmentation on {wins} of {n} paired seeds; the mean change is {diff.mean():+.2f} percentage points and original accuracy changes by {clean.mean():+.2f} points. The seedwise noisy differences are {', '.join(f'{d:+.2f}' for d in diff)} points. This small seed set is descriptive, and all seeds reuse the same test speech and noise. Relative to the stronger original baseline, continuous weighting {target_result} the project target of a two-point noisy gain with at most one point of original-audio loss (changes: {pink_target_delta:+.2f} noisy, {orig_target_delta:+.2f} original).
 
\textbf{{Weight controls.}} For the seed settings shared by all five methods, continuous weighting changes mean noisy accuracy by {matchdiff.mean():+.2f} points versus the matched constant and {tdiff.mean():+.2f} versus the threshold. The matched constant comparison tests whether the schedule adds value at the same expected coefficient. It does not equate the gradients, and the threshold comparison is not weight matched. These controls were designed after the milestone; they should be replicated on fresh noise before using them to choose an objective.

\textbf{{Performance by SNR.}} Figure~\ref{{fig:snr}} separates the four test conditions. Compared with augmentation, continuous weighting changes accuracy by {lowest:+.2f} points at 0 dB and {highest:+.2f} at 20 dB. An overall mean can hide such condition-specific changes. The four conditions share utterances and crop locations, so they are not independent samples.
\begin{{figure}}[H]\centering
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
speaker_sizes=np.asarray(esc["speaker_sizes"])
assert len(speaker_sizes)==audit["speakers"]["test"] and speaker_sizes.sum()==sum(audit["counts"]["test"].values())
def speaker_correct(m, seeds):
    return np.mean([
        np.sum([counts for cat in esc["runs"][f"{m}_seed{s}"]["speaker_correct_counts"].values() for counts in cat.values()],axis=0)
        for s in seeds],axis=0)
paired_correct=speaker_correct("adaptive",shared)-speaker_correct("augmentation",shared)
assert abs(100*paired_correct.sum()/(speaker_sizes.sum()*len(esc_names)*len(snrs))-esc_diff.mean())<1e-9
boot=np.random.default_rng(20261107).integers(len(speaker_sizes),size=(5000,len(speaker_sizes)))
boot_deltas=100*paired_correct[boot].sum(1)/(speaker_sizes[boot].sum(1)*len(esc_names)*len(snrs))
esc_lo,esc_hi=np.percentile(boot_deltas,[2.5,97.5])
category_diff={cat:(esc_vals("adaptive",shared,cat)-esc_vals("augmentation",shared,cat)).mean() for cat in esc_names}
catmin=min(category_diff,key=category_diff.get)
catmax=max(category_diff,key=category_diff.get)
without_max=np.mean([v for c,v in category_diff.items() if c!=catmax])
with (tex/"abstract_result.tex").open("a") as f:
    f.write(fr" On additive mixtures from six ESC-50 noise categories, the difference is {esc_diff.mean():+.2f} points. These results depend on the noise domain."+"\n")
pretty=lambda cat:cat.replace("_"," ")
main += fr"""
\textbf{{Environmental noise.}} On ESC-50 mixtures, the same frozen continuous checkpoints average {esc_vals("adaptive",shared).mean():.2f}\% accuracy, versus {esc_vals("augmentation",shared).mean():.2f}\% for augmentation ({esc_diff.mean():+.2f} points). The metric gives each category and SNR equal weight. The differences range from {category_diff[catmin]:+.2f} points for {pretty(catmin)} to {category_diff[catmax]:+.2f} for {pretty(catmax)}. Leaving out the largest-gain category reduces the mean difference to {without_max:+.2f} points. Table~\ref{{tab:esc}} breaks down the original methods by noise category. This tests new noise recordings, while sharing the original speech and relying on artificial additive mixtures. A paired speaker bootstrap yields [{esc_lo:+.2f}, {esc_hi:+.2f}] points (95\% percentile interval, conditional on these seeds and recordings). Two recordings per category are too few to generalize to the broader category.
"""

control_data = [(names[m], fmt(vals(m,all_shared,"clean")), fmt(vals(m,all_shared)), fmt(esc_vals(m,all_shared))) for m in names]
control_best = max(names, key=lambda m:vals(m,all_shared).mean())
esc_best = max(names,key=lambda m:esc_vals(m,all_shared).mean())
esc_match_delta = (esc_vals("adaptive",all_shared)-esc_vals("matched",all_shared)).mean()
main += table("Method & Original acc. & Pink-noise acc. & ESC-50 acc.",control_data,
    "Loss ablations on the common seed set ("+", ".join(map(str,all_shared))+"). Scores are percentages. ESC-50 averages the six categories and four SNRs.","tab:controls")
main += fr"""
Table~\ref{{tab:controls}} compares all five rules under identical seed settings. {names[control_best]} scores highest on pink noise ({vals(control_best,all_shared).mean():.2f}\%); {names[esc_best].lower()} scores highest on ESC-50 ({esc_vals(esc_best,all_shared).mean():.2f}\%). On ESC-50, continuous weighting changes accuracy by {esc_match_delta:+.2f} points compared with the matched constant. The ablations use a single seed, so their ordering is exploratory.

"""
diagnostic=json.loads((results/"prediction_diagnostics.json").read_text())
for r in rows:
    key=f"{r['method']}_seed{r['seed']}"
    assert diagnostic[key]["checkpoint_sha256"]==esc["runs"][key]["checkpoint_sha256"]
    for snr in snrs:
        assert diagnostic[key]["conditions"][str(snr)]["accuracy"] == runs[r["method"]][r["seed"]][str(snr)]["accuracy"]
def diag(m,s,field):
    return np.mean([diagnostic[f"{m}_seed{i}"]["conditions"][str(s)][field] for i in shared])
agree_delta=100*(diag("adaptive",0,"agreement")-diag("augmentation",0,"agreement"))
kl_base=diag("augmentation",0,"mean_kl")
kl_adapt=diag("adaptive",0,"mean_kl")
h16,h20=[np.mean([histories["adaptive",i][e-1]["validation"]["mean_noisy_accuracy"] for i in shared])*100 for e in [16,20]]
main += fr"""
\textbf{{Agreement and convergence.}} At 0 dB on pink noise, continuous weighting changes original-to-noisy top-1 agreement by {agree_delta:+.2f} points relative to augmentation, and the mean directional KL is {kl_adapt:.3f} versus {kl_base:.3f}. Agreement can preserve an error: for seed 0, adding 0 dB noise corrects {diagnostic["adaptive_seed0"]["conditions"]["0"]["corrected_original_errors"]} originally wrong predictions but introduces {diagnostic["adaptive_seed0"]["conditions"]["0"]["new_errors"]} new errors for continuous weighting. Accuracy, rather than agreement, is the selection criterion. Mean noisy validation accuracy for continuous weighting is {h16:.2f}\% at epoch 16 and {h20:.2f}\% at epoch 20. This late validation check describes convergence on white noise; it cannot distinguish memorization from a shift to other noise sources. Raw training losses are not directly comparable because the KL coefficients differ.
"""
put("results_body",main)
put("conclusion_result",fr"Continuous SNR weighting changes mean test accuracy by {diff.mean():+.2f} points on pink noise and {esc_diff.mean():+.2f} on the ESC-50 mixtures relative to supervised augmentation. The different noise domains show why a single synthetic noise source is insufficient for evaluating an objective. The weight-matched control indicates how much of the comparison survives when the expected coefficient is held fixed; the small seed and noise sets limit the conclusion.")
app="\n"+table("Method & Seed & Epoch & Val. noisy & Original & 0 dB & 5 dB & 10 dB & 20 dB",[
    (names[r["method"]],r["seed"],r["epoch"],*(f"{100*r[k]:.2f}" for k in ["val_noisy","original",*(f"snr_{s}" for s in snrs)])) for r in rows
],"Per-run accuracies (percent). Val. noisy is the white-noise validation score at the selected epoch; the remaining scores are test results.","tab:detail")
app+=table("True command & Augmentation & Continuous",[
    (label,f"{100*base_cm[i,i]/base_cm[i].sum():.1f}",f"{100*adapt_cm[i,i]/adapt_cm[i].sum():.1f}") for i,label in enumerate(labels)
],"Per-class recall at 0 dB, pooled over the common seeds (percent).","tab:recall")

app += r"\clearpage\section{Environmental noise and learning curves}"+"\n"
app+=table("ESC-50 category & Augmentation & Fixed & Continuous",[
    (pretty(cat),*(fmt(esc_vals(m,shared,cat)) for m in core)) for cat in esc_names
],"Mean test accuracy and sample standard deviation across common seeds (percent), averaging the four SNRs within each category.","tab:esc")
p=json.loads((results/"paired_analysis.json").read_text())["comparisons"]["adaptive_minus_augmentation"]
lo,hi=p["speaker_bootstrap_95_percentile_interval_pp"]
app += fr"""\par For ESC-50, the paired speaker bootstrap resamples speaker prefixes with replacement 5,000 times. Within each draw, it keeps all SNR and noise-category predictions for the sampled speakers, and averages paired differences across the same training seeds. This preserves within-speaker dependence. It does not resample the noise recordings or the seeds.\par\medskip
For milestone seed 0, 5,000 paired bootstrap draws resampling the 239 test speaker prefixes give a 95\% percentile interval of [{lo:+.2f}, {hi:+.2f}] points for continuous minus augmentation noisy accuracy. This is conditional on one training seed and pink-noise source, not an interval for cross-seed or cross-noise performance.
\begin{{figure}}[H]\centering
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
verification = {
    "status": "pass",
    "runs": [f"{r['method']}_seed{r['seed']}" for r in rows],
    "core_seeds": shared,
    "checks": ["speaker-prefix separation", "20-epoch histories", "validation-only checkpoint selection",
               "confusion-matrix supports", "accuracy and macro-F1 identities", "SNR averaging",
               "ESC-50 source separation", "checkpoint hashes", "regenerated prediction accuracy",
               "speaker-clustered difference identity"],
}
(results/"verification.json").write_text(json.dumps(verification, indent=2)+"\n")
print(json.dumps({"verified_runs":len(rows),"core_seeds":shared,"five_method_seeds":all_shared,"continuous":a.mean(),"augmentation":b.mean(),"difference":diff.mean(),"matched_difference":matchdiff.mean()},indent=2))
