# SOC Copilot — Phase I

Detects anomalous blocks in the HDFS log dataset (LogHub, 11 million lines) with
an Isolation Forest and an Autoencoder, combines the two scores, explains each
alert with SHAP and shows the results in a Streamlit dashboard.

## Layout

```
main.py              run the pipeline
soc_copilot/
  config.py          paths and settings
  parsing.py         log lines -> Drain3 templates
  features.py        one row of features per block
  split.py           train / calibration / selection / test
  detectors.py       Isolation Forest and Autoencoder
  fusion.py          combine the two scores
  severity.py        rank alerts
  evaluate.py        metrics and the no-ML baseline
dashboard/           Streamlit app (read-only)
tests/               unit tests
results/metrics.json results of the last full run
data/raw/            input files (only the labels are in Git)
```

## Run it

Python 3.10.

```powershell
python -m venv venv
```

```powershell
venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

Download the HDFS_v1 dataset from [LogHub](https://github.com/logpai/loghub) and
put `HDFS.log` in `data/raw/`. Then:

```powershell
python main.py
```

```powershell
streamlit run dashboard/app.py
```

```powershell
python -m unittest discover -s tests -t .
```

`python main.py --from features` or `--from train` reuses earlier output.

## Method

- A *block* is all log lines sharing one `blk_` ID. Its features are event
  counts per template, log level counts, duration, event and component counts.
- 80% of normal blocks train both models. The other normal blocks and all
  anomalies are divided 40/30/30 into calibration, selection and test.
  Anomalies from the same 10-minute window stay in one part.
- Scores are calibrated on the calibration part. The fusion weight and threshold
  are chosen on the selection part. Test blocks are used only for the results.
- Severity is a rank among alerts (top 1% Critical, next 4% High, next 15%
  Medium, rest Low), not a probability of attack.

## Results

Full dataset: 575,061 blocks. Measured on the 38,541 test blocks (5,047 anomalies).

| Method | Precision | Recall | F1 |
|---|---|---|---|
| Isolation Forest | 0.762 | 0.976 | 0.856 |
| Autoencoder | 0.831 | 0.979 | 0.899 |
| **Fusion (final decision)** | **0.994** | **0.961** | **0.977** |
| Rule without ML | 0.999 | 0.972 | 0.985 |

The fusion search gave the Isolation Forest a weight of 0, so the final decision
is the calibrated Autoencoder score with its own threshold. The rule without
machine learning (flag any template mix never seen in training) scores higher.

## Limits

- One dataset, about 39 hours of one system. Nothing here shows the models work
  on other logs.
- HDFS anomalies are easy to separate: a rule with no machine learning beats
  the models on this data.
- The test part has a far higher share of anomalies than the full dataset, so
  compare `precision_at_dataset_prevalence` in `results/metrics.json` too.
- An anomaly is not an attack, and a SHAP explanation is not a root cause.
