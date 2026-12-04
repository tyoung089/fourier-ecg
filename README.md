# Fourier ECG

ECE 5415 class project

This repository holds the core code of the project. The project asks whether perturbations in the Fourier domain help a 12-lead ECG classifier keep its accuracy at hospitals that it has never seen. One network, an xresnet1d50, is trained on PTB-XL with different training settings and tested on five external datasets, namely CPSC 2018, Georgia, Chapman, Ningbo and CODE-15%. The perturbations change the magnitude, the phase or both, either at random or adversarially, and either on the whole record or inside eight frequency bands over time. The report describes the methods and gives the results.

## Training

Every training setting is one run of `ecgfp/train.py`, and the setting is chosen with `--aug`.

```
python -m ecgfp.train --data data/arrays --out runs/plain
python -m ecgfp.train --data data/arrays --out runs/main --aug wavelet
```

The first command is plain training. The second is the main method, the adversarial phase perturbation in frequency bands over time. The other settings are listed by `python -m ecgfp.train --help`. Every setting runs by default at the strength used in the report, and `--level` changes it. Each run writes `best.pt`, the weights of the epoch with the best macro AUROC on PTB-XL fold 9, and `train_log.json`, which holds the training curve and the configuration. A GPU is used when one is available, and otherwise the code runs on the CPU.

## Data

The code reads a folder of preprocessed arrays with the following files.

```
classes.json            {"model_classes": [{"name": "AF"}, ...]}
norm_stats.json         {"mean_uV": ..., "std_uV": ...} over all values of the PTB-XL training folds
<dataset>_x.npy         int16 array (N, 12, 5000), microvolts at 500 Hz, leads I, II, III, aVR, aVL, aVF, V1 to V6
<dataset>_meta.parquet  one row per record with the columns x_index, kept, split and classes
```

In the metadata, `x_index` is the row of the record in the array, `kept` marks the records that are used, `split` is train, val or test for the PTB-XL folds 1 to 8, 9 and 10, and `classes` is a JSON list of diagnosis names. The labels follow the diagnosis codes of the PhysioNet/CinC Challenge 2020. The public datasets come from the following sources.

- PTB-XL, https://physionet.org/content/ptb-xl/1.0.3/
- CPSC 2018 and Georgia, from the PhysioNet/CinC Challenge 2020, https://physionet.org/content/challenge-2020/1.0.2/
- Chapman and Ningbo, from the large-scale 12-lead ECG database for arrhythmia study, https://physionet.org/content/ecg-arrhythmia/1.0.0/
- CODE-15%, https://zenodo.org/records/4916206

## Scoring

The AUROC of each scored diagnosis is computed by `auroc` in `ecgfp/metrics.py`, and the macro AUROC is the mean over the scored diagnoses of a dataset. The 95% intervals of the difference to plain training come from the two-level bootstrap `two_level` in `ecgfp/bootstrap.py`, which resamples the test records and the training runs.

## Requirements and test

The code needs the packages in `requirements.txt`, which are PyTorch, NumPy, SciPy, pandas with pyarrow, scikit-learn and pytest for the test, and it was tested with Python 3.10 and exactly these versions. The smoke test builds every training setting on synthetic data, takes one training step with each and runs two short trainings on a CPU.

```
pip install -r requirements.txt
python -m pytest tests -q
```

## Not included

This copy holds no data, no trained weights and no results. It also leaves out the scripts that built the arrays from the raw files, the script that scored the trained models at the test datasets, the job scripts of the compute cluster, the analysis and plotting scripts behind the report and the other augmentations that were tried during the project.
