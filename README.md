# Activity recognition from wearable accelerometers

CS 6140 Machine Learning  
Dishitha Gurram, Kalyana Mudumby and Anagha Suresh

A person who stands up and starts walking can do both within two seconds. A tracker that records only one activity for that interval loses part of the story. We use **multilabel classification** to identify which activities occur during each two-second window of everyday movement.

Wearing one sensor is simpler than wearing two. We used the HARTH dataset to investigate two questions.

1. How much does combining lower-back and right-thigh sensors improve recognition for people the model has never seen?
2. If someone wears only one sensor, which placement works better for each activity?

**Key finding.** The neural network scored 87.78% macro-F1 with both sensors, 80.10% with the thigh alone and 77.38% with the back alone. The thigh was better at recognizing standing, while the back was better at recognizing lying down.

[Quick start](#quick-start) · [Study design](#study-design) · [Findings](#findings)

## Quick start

Run [run_all.py](run_all.py) once to reproduce the results. All 22 recordings and the prepared data are included. A CPU is sufficient. You can also [view the saved comparison](results/figures/sensor_comparison.png) directly on GitHub.

Open a terminal in the extracted folder containing this README. Install the dependencies once with Python 3.13.

**macOS or Linux**

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Run the project**

```sh
python run_all.py
```

The script rebuilds 60,214 windows, fits the models using the [original validation settings](results/settings.json), evaluates all 12 configurations and creates the charts. It compares the new scores with the archived results. Small numerical differences can occur across systems.

Open `work/final_overall_metrics.csv` for the scores and `work/figures/sensor_comparison.png` for the chart. Reruns replace generated files in `work/` and preserve the archived [results](results/).

Two optional commands support a shorter review or a longer validation run.

| Command | Purpose |
|---|---|
| `python run_all.py --review` | Read the archived metrics and regenerate charts without training |
| `python run_all.py --repeat-validation` | Repeat the three-fold parameter search as well. Final evaluation still uses the original choices |

## Study design

```mermaid
flowchart LR
    A[Wearable recordings] --> B[Two-second windows]
    B --> C[Back only]
    B --> D[Thigh only]
    B --> E[Both sensors]
    C --> F[Train four classifiers per setup]
    D --> F
    E --> F
    F --> G[Compare on four unseen people]
```

### Data and activity labels

HARTH contains recordings from 22 people going about their daily activities. Each participant wore two accelerometers, one on the lower back and one on the right thigh. Each device measured acceleration along three axes.

We excluded S006 because its timestamps typically advance by 10 ms despite the documented 50 Hz rate. For the remaining 21 people we split at recording gaps and formed non-overlapping windows of 100 readings. Incomplete endings account for 31,219 discarded readings. The [audit](data/processed/dataset_summary.csv) shows the counts by person and activity.

We merged upstairs and downstairs into stairs and combined four cycling variants into cycling. This gave us eight activities across 60,214 windows.

| Walking | Running | Shuffling | Stairs | Standing | Sitting | Lying | Cycling |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 |

The example above represents 74 readings of standing and 26 of shuffling. Each activity with at least 10 readings receives a 1. This tells us which activities occurred, without specifying their order or the moment they changed. In total, 4,035 windows (6.7%) qualified for multiple labels.

### Features and models

For each axis, we calculated seven summary statistics, three frequency features and four averages over successive half-second intervals. These 14 features per axis give 42 per sensor and 84 together. The [feature list](data/processed/feature_names.json) records the column order.

We trained three multilabel models, a linear SVM, a random forest and a PyTorch neural network. A single-label SVM trained on the most frequent activity in each window served as the baseline. Testing all four models with each sensor setup gave us 12 configurations.

### Testing on new participants

We used 48,153 windows from 17 people for development. Three participant-grouped folds provided validation predictions for selecting model settings and per-activity cutoffs. The [validation tables](results/validation/) contain tuning scores. Final fits used all 17 development participants and were evaluated on 12,061 windows from S013, S017, S019 and S029. See [participant assignments](data/processed/participant_splits.json).

The original SVM and forest validation runs used scikit-learn 1.6.1. Final evaluation used 1.9.1, the version specified here. A fresh validation search may give slightly different scores or cutoffs. The shared implementation is in [src](src/).

## Findings

Test macro-F1 gives equal weight to each of the eight activities. Higher scores indicate better performance.

| Model | Back | Thigh | Both |
|---|---:|---:|---:|
| Single-label SVM baseline | 65.56% | 67.79% | 80.94% |
| Multilabel linear SVM | 70.55% | 75.62% | 80.77% |
| Random forest | 79.64% | 78.79% | 86.90% |
| Neural network | 77.38% | 80.10% | 87.78% |

Both sensors gave the highest overall macro-F1 for each classifier. The choice of a single sensor depended on the activity. For the neural network, the thigh scored 82.93% F1 for standing versus 40.66% for the back. For lying, the back scored 99.15% versus 73.39% for the thigh.

![DNN activity F1 by sensor placement](results/figures/activity_f1.png)

The combined neural network predicted the complete label set correctly in 324 of 764 mixed windows (42.41%). Its exact match rate on single-activity windows was 91.92%.

### Limitations

Only four people contributed test data, so small differences between models should be interpreted cautiously. Mixed windows were relatively rare. We report their exact match rate separately because an overall score can hide how often a model misses a second activity.

## Optional notebooks

For a step-by-step walkthrough, launch `python -m jupyter lab` and select **Run > Run All Cells** in a notebook. The command above already covers all five stages.

| Notebook | Purpose |
|---|---|
| [01 Data preprocessing](01_Data_Preprocessing.ipynb) | Check recordings, create windows, extract features and verify the participant splits |
| [02 Linear SVM](02_Linear_SVM.ipynb) | Evaluate the multilabel classifier and dominant-activity baseline |
| [03 Random forest](03_Random_Forest.ipynb) | Evaluate the multi-output forest |
| [04 DNN](04_DNN.ipynb) | Train and evaluate the PyTorch network |
| [05 Results analysis](05_Results_Analysis.ipynb) | Compare placements, individual activities and participants |

The model notebooks use the prepared files in `data/processed/` unless notebook 01 has rebuilt them in `work/data/`. All three fit fresh models with the [original settings](results/settings.json). Set `repeat_validation = True` to also repeat cross-validation. Test evaluation always uses the original frozen settings.

Notebook 05 reads the [saved tables](results/) until all 12 runs are available in `work/runs/`. It then compares the regenerated metrics with the saved tables and prints the largest difference. Charts are written to `work/figures/`.

## Dataset credit

Logacjov et al. [HARTH dataset](https://doi.org/10.24432/C5NC90), UCI Machine Learning Repository. See also [HARTH: A Human Activity Recognition Dataset for Machine Learning](https://doi.org/10.3390/s21237853).
