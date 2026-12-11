# The math behind the ECG project

The equations behind each stage, in pipeline order, with the numbers your script uses. Symbols: $x[n]$ is the ECG sample at index $n$, $f_s = 360$ Hz is the sampling rate, and $N$ is the number of samples.

---

## 1. The signal

Sampling turns a continuous voltage $x(t)$ into a list of numbers:

$$x[n] = x(nT), \qquad T = \frac{1}{f_s} = \frac{1}{360}\ \text{s} \approx 2.78\ \text{ms}$$

A 30-minute record holds $30 \times 60 \times 360 = 648{,}000$ samples (650,000 in the file).

## 2. Adding noise

`noise_level * randn(...)` adds **additive white Gaussian noise**:

$$\tilde{x}[n] = x[n] + \sigma\, w[n], \qquad w[n] \sim \mathcal{N}(0, 1), \quad \sigma = 0.2\ \text{mV}$$

So each noise sample is independent, with mean 0 and variance $\sigma^2 = 0.04\ \text{mV}^2$. About 68% of noise samples fall within ±0.2 mV and 95% within ±0.4 mV.

How strong the noise is compared to the signal is the **signal-to-noise ratio**:

$$\text{SNR}_{\text{dB}} = 10 \log_{10}\frac{P_{\text{signal}}}{P_{\text{noise}}} = 10 \log_{10}\frac{\frac{1}{N}\sum_n x[n]^2}{\sigma^2}$$

"White" means the noise power is spread evenly over all frequencies from 0 to $f_s/2 = 180$ Hz. That is why a high-pass filter at 0.5 Hz removes almost none of it (see section 3).

## 3. Butterworth high-pass filter

### 3a. The ideal shape

A Butterworth filter of order $N_f$ has the flattest possible passband. For a **high-pass** filter with cutoff $\omega_c$, its gain is:

$$|H(j\omega)|^2 = \frac{1}{1 + \left(\dfrac{\omega_c}{\omega}\right)^{2N_f}}$$

- Far above the cutoff ($\omega \gg \omega_c$), the gain is about 1, so the signal passes.
- At the cutoff ($\omega = \omega_c$), $|H|^2 = \tfrac12$. That is −3 dB, half the power.
- Below the cutoff, the gain falls by $20 N_f$ dB per decade. With $N_f = 4$ that is **80 dB per decade**. At 0.05 Hz the drift is cut by a factor of about $10^{4}$ in amplitude.

### 3b. Normalised cutoff

MATLAB's `butter` takes the cutoff as a fraction of the Nyquist frequency $f_s/2$:

$$W_n = \frac{f_c}{f_s/2} = \frac{0.5}{180} \approx 0.00278$$

### 3c. From analog to digital

`butter` designs the analog filter and converts it to a digital one with the **bilinear transform**:

$$s = \frac{2}{T}\cdot\frac{1 - z^{-1}}{1 + z^{-1}}$$

The cutoff is pre-warped first, because the bilinear transform squeezes the frequency axis:

$$\omega_a = \frac{2}{T}\tan\!\left(\frac{\omega_d T}{2}\right)$$

The result is a ratio of polynomials in $z^{-1}$:

$$H(z) = \frac{b_0 + b_1 z^{-1} + \dots + b_4 z^{-4}}{1 + a_1 z^{-1} + \dots + a_4 z^{-4}}$$

`[b, a]` holds these 5 + 5 coefficients.

### 3d. What `filter` actually computes

In the time domain, $H(z)$ becomes a **difference equation**. Each output sample is a weighted mix of recent inputs and recent outputs:

$$y[n] = \sum_{k=0}^{4} b_k\, \tilde{x}[n-k] \;-\; \sum_{k=1}^{4} a_k\, y[n-k]$$

### 3e. `filtfilt`: zero phase

A normal filter delays different frequencies by different amounts (phase distortion), which would warp the shape of the QRS complex. `filtfilt` filters forward, flips the result, filters again, and flips back:

$$y = \text{flip}\Big(\text{filter}\big(\text{flip}(\text{filter}(\tilde{x}))\big)\Big)$$

Running the filter twice multiplies its frequency response by its complex conjugate:

$$H_{\text{total}}(e^{j\omega}) = H(e^{j\omega})\,H^*(e^{j\omega}) = |H(e^{j\omega})|^2$$

The result is real, so the phase is **zero** and nothing is shifted in time. The trade-offs: the effective order doubles to 8, and the gain at the cutoff becomes −6 dB instead of −3 dB.

### 3f. What the filter removes from the noise

The white noise power is spread over 0 to 180 Hz. The fraction below 0.5 Hz is

$$\frac{0.5}{180} \approx 0.28\%$$

so the filter removes only about 0.3% of the added noise power. It mainly removes baseline wander, which sits below 0.5 Hz.

## 4. Statistical features

For a window $x_1, \dots, x_N$ (a whole record in the original, one beat in the corrected script):

| Feature | Formula | MATLAB |
|---|---|---|
| Mean | $\mu = \dfrac{1}{N}\displaystyle\sum_{i=1}^{N} x_i$ | `mean` |
| Median | middle value of the sorted $x$ (average of the two middle values if $N$ is even) | `median` |
| Standard deviation | $s = \sqrt{\dfrac{1}{N-1}\displaystyle\sum_{i=1}^{N}(x_i - \mu)^2}$ | `std` |
| Min / Max | $\min_i x_i$, $\ \max_i x_i$ | `min`, `max` |
| Skewness | $g_1 = \dfrac{\frac{1}{N}\sum (x_i-\mu)^3}{\left(\frac{1}{N}\sum (x_i-\mu)^2\right)^{3/2}}$ | `skewness` |
| Kurtosis | $g_2 = \dfrac{\frac{1}{N}\sum (x_i-\mu)^4}{\left(\frac{1}{N}\sum (x_i-\mu)^2\right)^{2}}$ | `kurtosis` |
| RR interval | $\text{RR}_k = \dfrac{r_k - r_{k-1}}{f_s}$ seconds, where $r_k$ is the sample index of beat $k$ | `diff(ann)/fs` |

What the numbers mean:
- **Mean:** after high-pass filtering it is close to 0. The filter removes the 0 Hz (DC) component, and the mean *is* the DC component, so it carries almost no information.
- **Standard deviation:** divides by $N-1$ (Bessel's correction) to give an unbiased estimate of the variance.
- **Skewness** $g_1$: 0 for a symmetric distribution. It is positive when the signal has a long upward tail, such as a tall upright R wave.
- **Kurtosis** $g_2$: 3 for a Gaussian. MATLAB reports this raw value, not "excess" kurtosis $g_2 - 3$. A narrow, spiky QRS gives a high value; a wide ventricular beat gives a lower one.
- **RR interval:** a premature beat has a short RR before it and a long, compensatory RR after it.

## 5. Input normalisation (`mapminmax`)

Each feature $j$ is rescaled to $[-1, 1]$ using its minimum and maximum over the training set:

$$x'_j = \frac{(y_{\max} - y_{\min})(x_j - x_{j,\min})}{x_{j,\max} - x_{j,\min}} + y_{\min}, \qquad y_{\min} = -1,\ y_{\max} = 1$$

This keeps a feature measured in millivolts² from drowning out one measured in seconds. It also keeps neuron inputs inside the range where $\tanh$ is not saturated (section 6).

## 6. The neural network: forward pass

Take a feature vector $\mathbf{x} \in \mathbb{R}^{d}$ (with $d = 9$ in the corrected script), a hidden layer of $H = 20$ neurons, and $C = 2$ output classes.

**Hidden layer:**

$$\mathbf{z}^{(1)} = W^{(1)}\mathbf{x} + \mathbf{b}^{(1)}, \qquad W^{(1)} \in \mathbb{R}^{20 \times 9},\ \mathbf{b}^{(1)} \in \mathbb{R}^{20}$$

$$\mathbf{h} = \tanh\!\big(\mathbf{z}^{(1)}\big), \qquad \tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}} = \frac{2}{1 + e^{-2z}} - 1$$

MATLAB calls this activation `tansig`. Its outputs lie in $(-1, 1)$, and its derivative is $1 - \tanh^2(z)$.

**Output layer:**

$$\mathbf{z}^{(2)} = W^{(2)}\mathbf{h} + \mathbf{b}^{(2)}, \qquad W^{(2)} \in \mathbb{R}^{2 \times 20},\ \mathbf{b}^{(2)} \in \mathbb{R}^{2}$$

The output step differs between the two network types:
- **`feedforwardnet` (your original):** a linear output, $\hat{\mathbf{y}} = \mathbf{z}^{(2)}$ (`purelin`). It is built for regression, which is why you had to `round` the output.
- **`patternnet` (corrected):** a **softmax** output, which turns the scores into class probabilities that sum to 1:

$$p_c = \frac{e^{z^{(2)}_c}}{\sum_{j=1}^{C} e^{z^{(2)}_j}}$$

**Number of parameters:**
- Corrected net: $20 \times 9 + 20 + 2 \times 20 + 2 = 242$ weights and biases.
- Your original `feedforwardnet([20, 10])` with 4 inputs and 4 outputs: $4\cdot20 + 20 + 20\cdot10 + 10 + 10\cdot4 + 4 = 354$ parameters, fitted to **2 examples**. With far more unknowns than equations, infinitely many weight settings fit the training data perfectly, so it cannot generalise.

## 7. Loss: measuring the error

Targets are one-hot encoded: normal is $\mathbf{t} = [1, 0]^T$ and abnormal is $[0, 1]^T$.

**Mean squared error** (the `feedforwardnet` default):

$$L_{\text{MSE}} = \frac{1}{M}\sum_{m=1}^{M}\sum_{c=1}^{C}\big(t_{mc} - \hat{y}_{mc}\big)^2$$

**Cross-entropy** (the `patternnet` default, better suited to classification):

$$L_{\text{CE}} = -\frac{1}{M}\sum_{m=1}^{M}\sum_{c=1}^{C} t_{mc}\,\log p_{mc}$$

Here $M$ is the number of training examples. Cross-entropy is 0 when the network gives probability 1 to the correct class. It grows without limit as that probability falls toward 0, which strongly punishes confident wrong answers.

## 8. Training: backpropagation and gradient descent

Training searches for the weights that minimise $L$. The gradient $\partial L / \partial W$ is the direction in which the loss rises fastest, so the weights are stepped the opposite way.

**Backpropagation** applies the chain rule layer by layer, from the output back to the input. For one example with softmax and cross-entropy:

1. Output error (a neat simplification of softmax combined with cross-entropy):
$$\boldsymbol{\delta}^{(2)} = \frac{\partial L}{\partial \mathbf{z}^{(2)}} = \mathbf{p} - \mathbf{t}$$
2. Output-layer gradients:
$$\frac{\partial L}{\partial W^{(2)}} = \boldsymbol{\delta}^{(2)}\,\mathbf{h}^{T}, \qquad \frac{\partial L}{\partial \mathbf{b}^{(2)}} = \boldsymbol{\delta}^{(2)}$$
3. Error sent back to the hidden layer, through the $\tanh$ derivative ($\odot$ is element-wise multiplication):
$$\boldsymbol{\delta}^{(1)} = \big(W^{(2)T}\boldsymbol{\delta}^{(2)}\big) \odot \big(1 - \mathbf{h}^{2}\big)$$
4. Hidden-layer gradients:
$$\frac{\partial L}{\partial W^{(1)}} = \boldsymbol{\delta}^{(1)}\,\mathbf{x}^{T}, \qquad \frac{\partial L}{\partial \mathbf{b}^{(1)}} = \boldsymbol{\delta}^{(1)}$$

**Plain gradient descent**, with learning rate $\eta$ (your `lr = 0.01`):

$$W \leftarrow W - \eta\,\frac{\partial L}{\partial W}$$

One pass over all training examples is an **epoch**.

**What MATLAB actually uses.** Plain gradient descent is `traingd`, but the defaults are smarter optimisers. They use the same gradients and don't have an `lr`, which is why that line had no effect.
- `trainlm` (Levenberg–Marquardt, the `feedforwardnet` default). With $J$ the Jacobian of the errors $\mathbf{e}$ with respect to the weights:
$$\Delta \mathbf{w} = -\big(J^{T}J + \mu I\big)^{-1} J^{T}\mathbf{e}$$
  A small $\mu$ behaves like Newton's method (fast). A large $\mu$ behaves like gradient descent with step $1/\mu$ (safe). $\mu$ adapts after every step.
- `trainscg` (scaled conjugate gradient, the `patternnet` default). Each step searches along a direction that combines the current gradient with previous directions, which avoids zig-zagging.

**Early stopping:** the loss is also tracked on a validation subset (15% of the training data). Training stops when validation loss has risen for 6 epochs in a row (`max_fail = 6`), before the network starts memorising.

## 9. Prediction

The predicted class is the most probable one:

$$\hat{c} = \arg\max_{c}\, p_c$$

In MATLAB this is `vec2ind(net(X'))`. With your original linear output, `round` did the same job by thresholding at 0.5.

## 10. Stratified split

Within each class $c$ of size $n_c$, `cvpartition(Y, 'HoldOut', 0.3)` puts about $\lfloor 0.3\, n_c \rceil$ examples in the test set. This keeps the class ratio the same in training and test:

$$\frac{n_{c,\text{test}}}{n_{\text{test}}} \approx \frac{n_c}{n}$$

## 11. Evaluation

From the confusion matrix, with abnormal as the positive class:

|  | Predicted abnormal | Predicted normal |
|---|---|---|
| **Actually abnormal** | TP | FN |
| **Actually normal** | FP | TN |

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN} \times 100\%$$

$$\text{Sensitivity (recall)} = \frac{TP}{TP + FN}, \qquad \text{Specificity} = \frac{TN}{TN + FP}, \qquad \text{Precision} = \frac{TP}{TP + FP}$$

Why accuracy alone can mislead: MIT-BIH beats are roughly 75% or more normal. A model that always answers "normal" scores about 75% accuracy with 0% sensitivity. That is why the corrected script balances the classes and shows a confusion chart.

Why your original accuracy was capped at 50%: the two test rows were identical, $\mathbf{x}_1 = \mathbf{x}_2$, but labelled 0 and 1. A network is a fixed function, so $f(\mathbf{x}_1) = f(\mathbf{x}_2)$, and exactly one of the two predictions must be wrong.

---

## The whole pipeline in one line

$$\hat{c} = \arg\max\ \text{softmax}\Big(W^{(2)}\tanh\big(W^{(1)}\,\text{mapminmax}\big(\phi(\text{filtfilt}(x + \sigma w))\big) + \mathbf{b}^{(1)}\big) + \mathbf{b}^{(2)}\Big)$$

Here $\phi(\cdot)$ is the feature extractor from section 4.
