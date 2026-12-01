# Noise-aware consistency for spoken command recognition

CS230 project by Prashanth Prashanth Yerramilli. The study compares supervised noise augmentation with fixed, continuous SNR-weighted, expected-weight-matched, and threshold consistency losses on ten classes from Speech Commands v2. All models use the same compact depthwise-separable CNN.

## Reproduce

Use Python 3.10+ and install the pinned dependencies in a virtual environment. The public dataset is downloaded separately and its SHA-256 is verified before extraction. Dataset license: CC BY 4.0 (see DATASET_LICENSE.txt).

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
mkdir -p data
curl -fL https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz -o data/speech_commands_v0.02.tar.gz
python experiment.py --data data --out results --prepare
python check_pipeline.py
python experiment.py --data data --out results --seed 0 --epochs 20 --methods augmentation,fixed,adaptive,matched,threshold
python experiment.py --data data --out results --seed 1 --epochs 20 --methods augmentation,fixed,adaptive
python fetch_esc50.py esc50
python evaluate_esc50.py --data data --noise esc50 --results results
python predict.py sample.wav --checkpoint results/adaptive_seed0/best.pt
```

An Apple GPU is used when PyTorch MPS is available. Otherwise the experiment uses CPU. Keep a separate output directory for altered settings because completed runs are skipped by method and seed. Each run selects the earliest checkpoint that maximizes mean validation accuracy at 0, 5, 10, and 20 dB. Test audio and noise are held out by speaker prefix and noise source; evaluation crops are deterministic. Exact hardware-level reproducibility is not guaranteed.

Methods change only the consistency weight: augmentation 0; fixed 1; adaptive linear from 0 at -5 dB to 1 at 20 dB; matched constant 0.5; threshold 1 at 5 dB and above, otherwise 0. Both views receive supervised cross entropy. The SNR is used during training and is not needed for inference.


ESC-50 evaluation uses 12 fold-5 clips from six categories. Source identifiers and content hashes are recorded alongside the metrics. ESC-50 is CC BY-NC 3.0; its audio is not included here. See [the dataset repository](https://github.com/karolpiczak/ESC-50).

Run `python diagnose_predictions.py --data data --results results` to reproduce the agreement diagnostics. `report_metrics.py <report-source-directory>` verifies split counts, selected epochs, scores, and checkpoint hashes, then generates the report tables and figures.

For the speaker-clustered seed-0 comparison, run `python paired_analysis.py --data data --out results` before regenerating report metrics.

The results archive contains the exact manifest, checkpoint files, histories, and metrics. Extract it at the project root to re-evaluate the saved checkpoints. The CSV gives one row per completed run. The primary pink-noise benchmark is the same held-out speech/noise setup as the milestone; ESC-50 supplies new noise recordings for a secondary evaluation.

## Report and results

The report uses the supplied CS230 LaTeX style. Extract `cs230_final_report_latex.zip` into a `report` directory (the complete project archive already contains it). Install a TeX distribution, then compile `report/main.tex` with `pdflatex`, `bibtex main`, and two further `pdflatex` passes from its directory. Regenerate tables with `python report_metrics.py report` after the evaluation scripts complete.

Training schedules use two matched seeds for the three primary methods and one seed for the two additional controls. The noise sources and test speech are shared across runs; seed variability does not measure generalization across new recording environments.
