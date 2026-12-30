# SOH-Continual-Learning
Supplementary materials for adaptive battery state-of-health estimation using continual learning and partial charging segment reconstruction.
# APNN-SOH-Estimation

## Overview

This repository provides supplementary materials for the manuscript:

**Adaptive state of health estimation towards EV fleets with heterogeneous
data: A continual learning framework with partial charging segment
reconstruction**

The materials are provided to facilitate the verification of SOH
estimation results, data partitioning procedures, and continual learning
performance.

## 1. SOH Estimation

The folder `01_SOH_Estimation` contains sample indices and prediction
results for four battery datasets under three missing-data scenarios.

### Battery datasets

- Oxford (LCO)
- LiNCA
- LiNCM
- LiFePO4

### Missing-data scenarios

- Case 1: Missing the initial 30% of the charging curve.
- Case 2: Missing the final 20% of the charging curve.
- Case 3: Missing both the initial 30% and final 20%.

### Compared methods

- M1: TCN
- M2: LSTM
- M3: Transformer
- M4: Mamba
- M5: BiLSTM-KAN

### Data partitioning

The sequence samples are chronologically divided into:

- Training set: 60%
- Validation set: 20%
- Test set: 20%

A sliding window of six consecutive cycles is used.
All sample indices are zero-based.

The prediction files contain measured and estimated SOH values
corresponding to Tables 8–10.

Experimental logs for all five methods under Case 2 are also provided.

## 2. Continual Learning

The folder `02_Continual_Learning` contains the following files:

| File | Description |
|------|-------------|
| Ten_runs_results.xlsx | Individual task scores over ten runs |
| Check.py | Statistical verification of ACC |
| Continual_models.py | Model architecture definitions for EWC and naive incremental learning |

### Task sequence

- Task A: Oxford
- Task B: LiNCA
- Task C: LiNCM
- Task D: LiFePO4

The continual learning experiments follow the task sequence
A → B → C → D.

## 3. Statistical Verification

Install the required dependencies:

```bash
pip install pandas openpyxl
```

Navigate to the continual learning folder:

```bash
cd 02_Continual_Learning
```

Run the verification script:

```bash
python Check.py
```

The script calculates:

- Mean ACC over ten runs.
- Sample standard deviation of ACC.
- The theoretical upper bound on the standard deviation of ACC.

### Expected results

| Method | Mean ACC (%) | SD of ACC | Upper bound |
|--------|--------------|-----------|-------------|
| EWC | 94.6567 | 0.7110 | 0.9081 |
| Naive incremental learning | 84.7236 | 0.6045 | 1.5441 |

## 4. Scope of the Supplementary Materials

This repository provides experimental results, sample indices,
selected experimental logs, model architecture definitions, and
statistical verification scripts associated with the revised manuscript.

The complete model training pipeline is not included.
