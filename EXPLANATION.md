# What the ECG project does, and how the neural network fits in

This explains each stage of your pipeline in plain language: what you did, how the code does it, and why. The last sections cover the neural network and the limits of the original script.

---

## The big picture

The goal is to teach a computer to look at a heart signal and say "normal" or "abnormal". The pipeline turns a raw signal into a few numbers that describe it, then a neural network learns which numbers point to which answer.

```
ECG signal -> add noise -> high-pass filter -> features (numbers) -> neural network -> normal / abnormal
```

---

## 1. Data acquisition

**What you did:** loaded ECG recordings from the MIT-BIH Arrhythmia Database.

**How:** `rdsamp('mitdb/100', 1)` from the WFDB Toolbox downloads record 100 from PhysioNet and returns channel 1 as a column of numbers. Each number is the heart's voltage (in millivolts) at one instant. MIT-BIH records 360 samples per second for 30 minutes, so each record is about 650,000 numbers.

**Why these records:** record 100 is mostly normal beats; record 105 has many abnormal beats and is also very noisy. Record 102 (your test record) is a patient with a pacemaker.

**Why MIT-BIH:** it is the standard benchmark. Every beat has been labelled by cardiologists, so there is a reliable "correct answer" to train and test against.

## 2. Visualisation

**What you did:** plotted the raw signals.

**How:** `plot(normal_ecg(:,1))` draws voltage against sample number. You can see the repeating pattern of each heartbeat (the P wave, the tall QRS spike, the T wave) and the slow drift of the baseline.

**Why:** to check the data loaded correctly and to see the difference between the signals by eye before doing anything automatic.

## 3. Adding noise

**What you did:** added random noise to simulate a messier, real-world recording.

**How:** `noise_level * randn(...)` makes random numbers from a bell curve with a standard deviation of 0.2 mV, one for each sample. These are added to the signal sample by sample.

**Why:** to test whether the pipeline still works when the signal isn't clean, as with a cheap sensor or a patient who is moving.

## 4. Butterworth high-pass filter

**What you did:** filtered the noisy signal to remove low-frequency components.

**How:**
- `butter(4, 0.5/(360/2), 'high')` designs a 4th-order Butterworth filter that lets through frequencies above 0.5 Hz and blocks those below. The cutoff is divided by half the sampling rate (180 Hz) because MATLAB expects it as a fraction of that.
- `filtfilt(b, a, signal)` runs the filter forward and then backward. This avoids shifting the waves in time, which matters because the timing of ECG waves is meaningful.

**Why:** below 0.5 Hz is mostly *baseline wander*, a slow up-and-down drift caused by breathing and electrode movement. Removing it centres the signal around zero so beats are comparable.

**Worth knowing:** a high-pass filter does **not** remove the random noise you added in step 3. That noise covers all frequencies, so most of it passes straight through. To reduce it you would also need a low-pass filter (for example, a band-pass of 0.5 to 40 Hz). What the filter really cleans up is the drift already present in MIT-BIH.

## 5. Feature extraction

**What you did:** summarised each filtered signal with a few statistics: mean, standard deviation, minimum and maximum. Your write-up also mentions median, skewness and kurtosis.

**How, and what each one means:**

| Feature | What it measures | Why it might separate normal from abnormal |
|---|---|---|
| Mean | Average voltage | Close to 0 after high-pass filtering, so it carries little information |
| Median | Middle value | Less affected by the tall spikes than the mean |
| Std | How spread out the values are | Abnormal beats are often wider and larger, so they spread more |
| Min / Max | Lowest and highest voltage | Ventricular beats often have deeper or taller deflections |
| Skewness | Whether the signal leans to one side | Changes when the QRS points upward or downward |
| Kurtosis | How "peaky" the signal is | A narrow normal QRS is very peaky; a wide abnormal one is less so |

**Why:** a neural network needs a fixed-length list of numbers as input. Features shrink 650,000 samples (or one beat's few hundred samples) down to a handful of meaningful numbers.

## 6. Feature table

**What you did:** put the normal and abnormal statistics side by side in a MATLAB `table`.

**Why:** it lets a person see at a glance which features differ between the two classes. Features that look the same in both columns are unlikely to help the classifier.

## 7. Building X and Y

**What you did:** stacked the features into a matrix `X` and the labels into `Y`.

**The idea:** in machine learning, `X` has **one row per example** and one column per feature. `Y` has **one label per example** (0 = normal, 1 = abnormal). The network learns the mapping from a row of `X` to its label in `Y`.

## 8. Train/test split

**The idea:** you train on one part of the data and measure accuracy on a part the network has never seen. A *stratified* split keeps the same normal/abnormal ratio in both parts, so the test isn't accidentally all one class.

---

## How the neural network is applied

### What a neural network is here

A feedforward neural network is a function that takes your feature numbers and outputs a decision. It has layers:

```
 Input layer          Hidden layer            Output layer
 (your features)      (20 neurons)            (the decision)

  mean    ─┐
  std     ─┼──►  each neuron computes  ──►   score for "normal"
  min     ─┤     weighted sum + bias,         score for "abnormal"
  max     ─┤     then a squashing
  ...     ─┘     function (tanh)              -> pick the larger
```

1. **Input layer:** one input per feature. Before anything else, MATLAB rescales each feature to the range -1 to 1 (`mapminmax`). Without that, a feature measured in large numbers would drown out one measured in small numbers. This is the "normalization" step in your write-up, and MATLAB does it automatically.
2. **Hidden layer:** each neuron multiplies every input by a weight, adds them up with a bias, and passes the result through a non-linear function. Different neurons learn to respond to different combinations, for example "large spread *and* low peakiness". The non-linearity is what lets the network learn curved decision boundaries instead of just straight lines.
3. **Output layer:** combines the hidden neurons into a score for each class. The class with the higher score is the prediction.

### Training: how it learns

1. The weights start out random.
2. The network predicts labels for the training examples.
3. The error is measured (how far the predictions are from the true labels).
4. **Backpropagation** works out how much each weight contributed to the error, and the optimiser nudges every weight in the direction that reduces it.
5. Steps 2 to 4 repeat. One pass over all training data is an **epoch**. Training stops at the epoch limit or when performance on a validation subset stops improving, which prevents memorising the training data (*overfitting*).

`train(net, X', Y')` does all of this. MATLAB expects one example per **column**, which is why the matrices are transposed with `'`.

### Prediction and accuracy

`net(x_test')` runs new feature rows through the trained weights and gives class scores. Rounding them, or picking the larger score, gives the predicted label. Accuracy is the share of test examples where the prediction matches the true label:

```
accuracy = (number correct / number of test examples) x 100
```

### Why a neural network for ECG

- The relationship between features and heart conditions isn't a simple threshold. Several features interact, and a network can learn those interactions from examples instead of hand-written rules.
- Once trained, it classifies a beat in microseconds, so it could run continuously on a monitor or a wearable.
- The same idea scales up: more advanced systems (convolutional or recurrent networks) skip hand-made features and learn directly from the raw waveform.

---

## Honest limits of the original setup

These matter if you present the project.

1. **Only 2 training examples.** Features were computed over two whole 30-minute recordings, giving one row for "normal" and one for "abnormal". A network can't learn a pattern from two points; it can only memorise them. Real training needs thousands of examples, which is why the corrected script uses **one row per heartbeat**.
2. **Each record isn't purely one class.** Record 105 contains mostly *normal* beats, plus abnormal ones and a lot of noise. Calling the whole record "abnormal" mislabels most of it. The beat annotations give the true label for each beat.
3. **The test can't be passed.** The test set is record 102's features copied twice, once labelled 0 and once labelled 1. The network gives the same answer for identical inputs, so one of the two is always wrong. Accuracy is capped at 50% and says nothing about the model.
4. **Labels have the wrong shape.** `Y` is a 2x4 matrix, so the network was asked to output 4 numbers per example rather than one class.
5. **Two hidden layers, not one.** `feedforwardnet([20, 10])` creates two hidden layers (20 neurons, then 10), unlike the write-up's description. `patternnet(20)` matches the description and is designed for classification.
6. **The learning rate setting is ignored.** The default training method (`trainlm`) doesn't use `lr`, so changing it has no effect.
7. **No real split.** The "stratified split" described in the write-up isn't in the code; `X(1:2, 1:4)` just takes all the data.
8. **The accuracy number is never measured.** The write-up says "X%" because the original code can't produce a meaningful number. Run the corrected script ([ecg_classify.m](ecg_classify.m)) to get a real figure to report.
9. **Even with the fix, accuracy is optimistic.** Beats from the same patient appear in both training and test sets. A stricter evaluation trains on some patients and tests on different ones.

The ideas in the project (filtering, statistical features, a neural network classifier, stratified evaluation) are sound and standard. The fix is in how the data is cut up and labelled, and the corrected script does that while keeping your pipeline the same.
