# ECG Classification (MIT-BIH, high-pass filter, neural network): step-by-step

This guide gets the project running in MATLAB, explains the bugs in the original script, and gives a corrected script: [ecg_classify.m](ecg_classify.m).

> Not run here: there is no MATLAB in this environment and PhysioNet was unreachable, so the code was checked by reading only. Expected numbers below are typical values, not measured ones.

---

## 1. Install MATLAB and toolboxes

1. Install MATLAB R2021a or newer (MATLAB Online also works and needs no install).
2. In MATLAB, open **Home > Add-Ons > Get Add-Ons** and install:
   - **Signal Processing Toolbox** for `butter`, `filtfilt`
   - **Statistics and Machine Learning Toolbox** for `skewness`, `kurtosis`, `cvpartition`
   - **Deep Learning Toolbox** (formerly Neural Network Toolbox) for `patternnet`, `train`
3. Check with `ver` in the Command Window; all three should be listed.

## 2. Install the WFDB Toolbox for MATLAB

`rdsamp` and `rdann` are not part of MATLAB; they come from PhysioNet's WFDB Toolbox.

1. Download the toolbox zip from https://physionet.org/content/wfdb-matlab/ (file `wfdb-app-toolbox-0-10-0.zip`).
2. Unzip it somewhere permanent, for example `C:\matlab\wfdb` or `~/matlab/wfdb`.
3. In MATLAB:
   ```matlab
   cd ~/matlab/wfdb            % the folder you unzipped into
   addpath(fullfile(pwd, 'mcode'))
   savepath                    % keep it on the path after restart
   ```
4. Test it:
   ```matlab
   [sig, fs] = rdsamp('mitdb/100', 1, 3600);   % first 10 s of record 100, lead 1
   size(sig)   % should be 3600 x 1
   fs          % should be 360
   ```
   The first call downloads native libraries and may take a minute.

## 3. Get the MIT-BIH data

Nothing to do if you are online: `rdsamp('mitdb/100', ...)` streams the record from PhysioNet.

To work offline, download the database from https://physionet.org/content/mitdb/1.0.0/ (the "Download the ZIP file" link), unzip it, `cd` into the folder that contains `100.dat`, `100.hea`, `100.atr`, and use record names without the prefix (`rdsamp('100', 1)`). In the script, change `rec = ['mitdb/' records{r}]` to `rec = records{r}`.

## 4. Save and run

1. Put [ecg_classify.m](ecg_classify.m) in a folder, open it in MATLAB, and set that folder as the current folder.
2. Press **Run** (or type `ecg_classify`).
3. Reading the 11 records takes a few minutes online; each is 30 minutes of ECG (650,000 samples).

## 5. What you should see

- **Two figures**: a normal record (100) and an abnormal one (119), each with original, noisy, and filtered traces of the first 10 s. The high-pass filter removes the baseline drift; it does not remove the added white noise (that would need a low-pass filter).
- **Console**: `Reading mitdb/100 ...` per record, then the beat counts (roughly 20,000+ beats total, with normal beats outnumbering abnormal ones several times over).
- **Feature table**: the mean of each feature for normal vs abnormal beats.
- **Training window** (`nntraintool`): training stops at 300 epochs or earlier when validation error stops improving.
- **Accuracy line**: `Test accuracy: XX.XX% on N beats`. Expect something in the 90s with the RR-interval features; without them (statistics of the beat window only) expect noticeably lower.
- **Confusion chart** of normal (0) vs abnormal (1) on the test set.

Put that measured number in the "Results: X%" line of your write-up.

---

## 6. Bugs in the original script

| # | Problem | Effect | Fix in the new script |
|---|---------|--------|-----------------------|
| 1 | Features are computed over a whole 30-minute record, so the training set is **2 samples** in total (one normal, one abnormal). | Nothing can be learned from 2 points; any accuracy is chance. | Segment each record into **beats** using the `atr` annotations, giving one feature row per beat (thousands of samples). |
| 2 | `Y = [zeros(1,4); ones(1,4)]` makes labels a **2x4 matrix**. | The net is trained to output 4 numbers per sample, not one class. | One label per row: `0` normal, `1` abnormal (one-hot encoded for `patternnet`). |
| 3 | Test set is record 102 duplicated twice, labelled **both 0 and 1**. | The same input can't match both labels, so accuracy is capped at 50% and meaningless. Record 102 is also a paced record, neither clean "normal" nor "abnormal". | Hold out 30% of beats with `cvpartition`, labels taken from the cardiologist annotations. |
| 4 | "Stratified split" in the write-up, but `X(1:2,1:4)` just takes all data. | No real split. | `cvpartition(Y, 'HoldOut', 0.3)` is stratified by class. |
| 5 | `feedforwardnet([20, 10])` has **two** hidden layers (20 and 10), but the comment and write-up say one. | Mismatch with the description. | `patternnet(20)`: one hidden layer of 20, softmax output, built for classification. |
| 6 | `net.trainParam.lr = 0.01` | `feedforwardnet` trains with `trainlm` and `patternnet` with `trainscg`; neither uses `lr`, so this line does nothing (or errors in some versions). | Removed. To tune a learning rate, set `net.trainFcn = 'traingdx'` first. |
| 7 | `sum(Y_pred == y_test') / length(y_test)` on matrices | Gives a vector of per-column sums, not one accuracy number. | `mean(Ypred == Yte) * 100` on vectors. |
| 8 | `normal_ecg = rdsamp(...)` assumes the first output is the signal. | In old WFDB versions (before 0.9) the first output was the **time vector**, so you would be classifying time stamps. | Uses toolbox 0.10.0, where the first output is the signal; `sig(:)` forces a column. Check `size(sig)` is `650000 x 1`. |
| 9 | No `rng` seed. | Different noise and results every run. | `rng(0)` at the top. |

The "normalization layer" in the write-up already exists: MATLAB networks apply `mapminmax` to inputs by default (`net.inputs{1}.processFcns`), and the script prints it.

## 7. What the new script does differently

1. Reads 11 records that mix normal and arrhythmic beats (100, 101, 103, 105, 106, 119, 200, 203, 208, 213, 233).
2. Adds noise and applies the same 4th-order 0.5 Hz Butterworth high-pass with `filtfilt` as before.
3. Reads the beat annotations with `rdann(rec, 'atr')`. Beats labelled N, L, R, e, j are **normal**; A, a, J, S, V, E, F are **abnormal**; rhythm and noise markers are dropped.
4. Cuts a window from 0.25 s before to 0.40 s after each R peak and computes mean, median, std, min, max, skewness, kurtosis, plus the previous and next RR intervals (RR timing is the strongest clue for premature beats).
5. Downsamples normal beats so both classes are equal size, then does a stratified 70/30 split.
6. Trains `patternnet(20)` and reports accuracy and a confusion chart on the held-out 30%.

## 8. Things to say honestly in the write-up

- Beats from the same patient appear in both train and test, so accuracy is optimistic. A stricter test trains on some records and tests on different records (the "inter-patient" split, e.g. the de Chazal DS1/DS2 split).
- Adding noise and then high-passing is a simulation exercise; the filter mainly removes baseline wander, which MIT-BIH already contains.
- Report the confusion matrix (sensitivity for abnormal beats), not only accuracy.
