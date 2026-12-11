%% ECG beat classification: normal vs abnormal (MIT-BIH Arrhythmia Database)
% Pipeline: load -> add noise -> Butterworth high-pass -> per-beat statistical
% features -> stratified split -> one-hidden-layer neural network -> accuracy.
% Needs: Signal Processing, Statistics and Machine Learning, Deep Learning
% Toolboxes, plus the WFDB Toolbox for MATLAB on the path.

clear; clc; close all;
rng(0);                                  % reproducible noise, split and training

%% Settings
records     = {'100','101','103','105','106','119','200','203','208','213','233'};
lead        = 1;                         % MLII lead
fs          = 360;                       % MIT-BIH sampling rate (Hz)
noise_level = 0.2;                       % std of added Gaussian noise (mV)
order       = 4;
cutoff_freq = 0.5;                       % Hz
pre         = round(0.25*fs);            % samples before the R peak
post        = round(0.40*fs);            % samples after the R peak

normalSyms   = 'NLRej';                  % normal, bundle branch blocks, escape
abnormalSyms = 'AaJSVEF';                % atrial/nodal/ventricular ectopic, fusion

[b, a] = butter(order, cutoff_freq/(fs/2), 'high');

%% Visualise one normal and one abnormal record (first 10 s)
show = {'100', 'Normal ECG (record 100)'; '119', 'Abnormal ECG (record 119)'};
for s = 1:size(show,1)
    sig   = double(rdsamp(['mitdb/' show{s,1}], lead));
    sig   = sig(:);
    noisy = sig + noise_level*randn(size(sig));
    filt  = filtfilt(b, a, noisy);
    n = 1:10*fs;  t = (n-1)/fs;
    figure('Name', show{s,2});
    subplot(3,1,1); plot(t, sig(n));   title([show{s,2} ' - original']); ylabel('mV');
    subplot(3,1,2); plot(t, noisy(n)); title('With added noise');         ylabel('mV');
    subplot(3,1,3); plot(t, filt(n));  title('After high-pass filter');   ylabel('mV'); xlabel('Time (s)');
end

%% Build the dataset: one feature row and one label per beat
featNames = {'Mean','Median','Std','Min','Max','Skewness','Kurtosis','PreRR','PostRR'};
Xc = cell(numel(records),1);  Yc = cell(numel(records),1);

for r = 1:numel(records)
    rec = ['mitdb/' records{r}];
    fprintf('Reading %s ...\n', rec);

    sig   = double(rdsamp(rec, lead));
    sig   = sig(:);                                  % force a column vector
    noisy = sig + noise_level*randn(size(sig));
    filt  = filtfilt(b, a, noisy);

    [ann, type] = rdann(rec, 'atr');
    ann  = ann(:);  type = type(:)';
    keep = ismember(type, [normalSyms abnormalSyms]); % drop rhythm/noise markers
    ann  = ann(keep);  type = type(keep);
    rr   = diff(ann)/fs;                              % RR intervals in seconds

    n = numel(ann);
    F = nan(n, numel(featNames));  L = nan(n,1);
    for k = 2:n-1
        i0 = ann(k) - pre;  i1 = ann(k) + post;
        if i0 < 1 || i1 > numel(filt), continue; end
        w = filt(i0:i1);
        F(k,:) = [mean(w), median(w), std(w), min(w), max(w), ...
                  skewness(w), kurtosis(w), rr(k-1), rr(k)];
        L(k)   = ismember(type(k), abnormalSyms);     % 0 = normal, 1 = abnormal
    end
    ok = ~isnan(L);
    Xc{r} = F(ok,:);  Yc{r} = L(ok);
end

X = vertcat(Xc{:});
Y = vertcat(Yc{:});
fprintf('\nTotal beats: %d  (normal %d, abnormal %d)\n', numel(Y), sum(Y==0), sum(Y==1));

%% Feature table: class means
T = array2table([mean(X(Y==0,:))', mean(X(Y==1,:))'], ...
    'VariableNames', {'Normal','Abnormal'}, 'RowNames', featNames);
disp(T);

%% Balance classes by downsampling the majority class
idxN = find(Y==0);  idxA = find(Y==1);
nMin = min(numel(idxN), numel(idxA));
sel  = [idxN(randperm(numel(idxN), nMin)); idxA(randperm(numel(idxA), nMin))];
X = X(sel,:);  Y = Y(sel);

%% Stratified 70/30 train/test split
cv  = cvpartition(Y, 'HoldOut', 0.3);
Xtr = X(training(cv),:);  Ytr = Y(training(cv));
Xte = X(test(cv),:);      Yte = Y(test(cv));

%% Neural network: ONE hidden layer with 20 neurons
net = patternnet(20);
net.trainParam.epochs     = 300;
net.divideParam.trainRatio = 0.85;       % validation set for early stopping
net.divideParam.valRatio   = 0.15;
net.divideParam.testRatio  = 0;          % our own held-out test set is used instead
% Input normalisation (mapminmax) is applied by default:
disp(net.inputs{1}.processFcns);

Ttr = full(ind2vec(Ytr' + 1));           % one-hot targets, 2 x N
net = train(net, Xtr', Ttr);

%% Evaluate on the untouched test set
Ypred    = vec2ind(net(Xte'))' - 1;
accuracy = mean(Ypred == Yte) * 100;
fprintf('\nTest accuracy: %.2f%% on %d beats\n', accuracy, numel(Yte));

figure;
confusionchart(Yte, Ypred, 'RowSummary','row-normalized', ...
    'Title', sprintf('Test accuracy %.2f%%', accuracy));
