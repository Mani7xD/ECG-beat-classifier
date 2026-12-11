# ECG Beat Classification: Normal vs Abnormal (MIT-BIH)

Classifies individual heartbeats as **normal** or **abnormal** using a noise → Butterworth high-pass filter → statistical beat features → one-hidden-layer neural network pipeline.

**Live demo:** <PASTE YOUR HUGGING FACE SPACE LINK HERE>
**Run it yourself:** <PASTE YOUR COLAB LINK HERE>

> Educational project. Not a medical device and not for diagnosis.

## Pipeline

```
ECG signal -> add Gaussian noise (0.2 mV) -> 4th-order Butterworth high-pass (0.5 Hz, zero-phase)
-> per-beat window (0.25 s before / 0.40 s after R peak)
-> 9 features: mean, median, std, min, max, skewness, kurtosis, previous RR, next RR
-> balance classes -> MLP (1 hidden layer, 20 tanh neurons) -> normal / abnormal
```

- **Data:** MIT-BIH Arrhythmia Database (PhysioNet), 11 records, lead MLII, 360 Hz.
- **Labels:** from the cardiologist beat annotations. N, L, R, e, j = normal; A, a, J, S, V, E, F = abnormal.

## Results

27,639 beats from 11 records (22,467 normal, 5,172 abnormal).

| Evaluation | Accuracy | Sensitivity | Specificity | Precision |
|---|---|---|---|---|
| A. Random beat-level 70/30 split (balanced test set, 3,104 beats) | 90.9% | 90.5% | 91.3% | 91.2% |
| B. Inter-patient, pooled over 5 folds (realistic class mix) | 84.1% | 85.8% | 83.7% | 54.8% |

**A is optimistic**: beats from the same patient appear in both train and test. **B is the realistic figure**: every test record is unseen in training.

Inter-patient results per fold:

| Test records | Accuracy | Sensitivity | Specificity |
|---|---|---|---|
| 119, 213 | 59.0% | 95.8% | 49.7% |
| 106, 233 | 91.0% | 98.6% | 88.3% |
| 101, 103, 203 | 86.9% | 98.7% | 86.1% |
| 100, 208 | 88.7% | 58.3% | 99.8% |
| 105, 200 | 94.4% | 91.0% | 95.1% |

![confusion matrix, inter-patient](results/confusion_inter_patient.png)

Key observations:
- Performance varies a lot between patients. Records 119 and 213 produce many false alarms (specificity 49.7%), while records 100 and 208 hide many abnormal beats (sensitivity 58.3%).
- Precision under realistic conditions is 54.8%: abnormal beats are only about 19% of the data, so roughly 45% of abnormal predictions are false alarms.
- Beat timing matters: abnormal beats arrive early (mean previous RR 0.50 s vs 0.77 s for normal) and are wider and more spread out (std 0.66 vs 0.40 mV).
- Re-running with different random seeds moves the pooled accuracy by about +/-1-3 points (`python/ablation.py`), so treat differences of a couple of points as noise.

## Repository layout

```
python/   ecg_classify.py        full pipeline (Python)
          ablation.py            feature ablation (multi-seed, inter-patient)
matlab/   ecg_classify_full.m    same pipeline (MATLAB)
app/      app.py                 Streamlit demo (deployed on Hugging Face Spaces)
docs/     EXPLANATION.md, GUIDE.md, MATH.md, paper
results/  figures, metrics.json, feature_table.csv, model.joblib
```

## Run it

```bash
pip install -r requirements.txt
python python/ecg_classify.py        # writes everything to ./results/
```

Or open the Colab notebook linked above. MATLAB users: see `docs/GUIDE.md`.

## Limitations

- Only 11 records; results may not generalise to other patients or devices.
- Noise is simulated white Gaussian noise, and a high-pass filter mainly removes baseline wander, not this noise.
- Simple statistical features; deep models on the raw waveform usually do better.
- Binary normal/abnormal only; no arrhythmia type classification.

## Credits

- Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Eng Med Biol 20(3):45-50, 2001.
- Goldberger AL et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 101(23):e215-e220, 2000.

## License

MIT (code), Copyright Manishika. The MIT-BIH data has its own terms on PhysioNet.
