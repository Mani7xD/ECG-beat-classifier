%% ECG beat classification: normal vs abnormal (MIT-BIH Arrhythmia Database)
% Pipeline: load -> add noise -> Butterworth high-pass -> per-beat statistical
% features -> balance classes -> stratified 70/30 split -> one-hidden-layer
% neural network -> accuracy, sensitivity, specificity.
% Extra: a stricter inter-patient evaluation (test on records never seen in training).
%
% Needs: Signal Processing, Statistics and Machine Learning, Deep Learning
% Toolboxes, plus the WFDB Toolbox for MATLAB on the path (see GUIDE.md).
% Run:   ecg_classify_full        (needs R2018b or newer for confusionchart)
% Output: everything is written to the folder ./results/
%
% Local functions are at the bottom of this file (script files need R2016b+).

clear; clc; close all;

%% Settings
records     = {'100','101','103','105','106','119','200','203','208','213','233'};
lead        = 1;                         % MLII lead
fs          = 360;                       % MIT-BIH sampling rate (Hz)
noiseLevel  = 0.2;                       % std of added Gaussian noise (mV)
order       = 4;                         % Butterworth order
cutoffFreq  = 0.5;                       % Hz
pre         = round(0.25*fs);            % samples before the R peak (90)
post        = round(0.40*fs);            % samples after the R peak (144)
seed        = 0;                         % reproducible noise, split and training
outDir      = 'results';
runInterPatient = true;                  % extra, stricter evaluation

normalSyms   = 'NLRej';                  % normal, bundle branch blocks, escape
abnormalSyms = 'AaJSVEF';                % atrial/nodal/ventricular ectopic, fusion

showRecs = {'100', 'Normal ECG (record 100)'; ...
            '119', 'Abnormal ECG (record 119)'};

featNames = {'Mean','Median','Std','Min','Max','Skewness','Kurtosis','PreRR','PostRR'};

if ~exist(outDir, 'dir'), mkdir(outDir); end
rng(seed);

% 4th-order Butterworth high-pass as second-order sections (numerically
% safer than [b,a] for a cutoff this low).
[z, p, k] = butter(order, cutoffFreq/(fs/2), 'high');
[sos, g]  = zp2sos(z, p, k);

%% 1. Visualise one normal and one abnormal record (first 10 s)
for s = 1:size(showRecs,1)
    sig = readSignal(['mitdb/' showRecs{s,1}], lead);
    rng(seed + 100 + s);
    noisy = sig + noiseLevel*randn(size(sig));
    filt  = filtfilt(sos, g, noisy);
    n = 1:10*fs;  t = (n-1)/fs;
    fig = figure('Name', showRecs{s,2}, 'Position', [100 100 900 650]);
    subplot(3,1,1); plot(t, sig(n));   title([showRecs{s,2} ' - original']); ylabel('mV');
    subplot(3,1,2); plot(t, noisy(n)); title('With added noise');            ylabel('mV');
    subplot(3,1,3); plot(t, filt(n));  title('After high-pass filter');      ylabel('mV'); xlabel('Time (s)');
    saveFig(fig, fullfile(outDir, ['ecg_' showRecs{s,1} '_filtering.png']));
end

%% 2. Build the dataset: one feature row and one label per beat
cacheFile = fullfile(outDir, 'beats_cache.mat');
meta = sprintf('%s|%g|%d|%g|%d|%d|%d', strjoin(records, ','), noiseLevel, order, ...
               cutoffFreq, pre, post, seed);
useCache = false;
if exist(cacheFile, 'file')
    C = load(cacheFile);
    if isfield(C, 'meta') && strcmp(C.meta, meta)
        X = C.X;  Y = C.Y;  G = C.G;
        useCache = true;
        fprintf('Loaded cached beats from %s (delete it to rebuild)\n', cacheFile);
    end
end

if ~useCache
    Xc = cell(numel(records),1);  Yc = cell(numel(records),1);  Gc = cell(numel(records),1);
    for r = 1:numel(records)
        rec = ['mitdb/' records{r}];
        fprintf('Reading %s ...\n', rec);

        sig = readSignal(rec, lead);
        rng(seed + r);
        noisy = sig + noiseLevel*randn(size(sig));
        filt  = filtfilt(sos, g, noisy);

        [ann, type] = rdann(rec, 'atr');
        [F, L] = extractBeats(filt, ann(:), type(:)', fs, pre, post, ...
                              normalSyms, abnormalSyms);
        Xc{r} = F;  Yc{r} = L;  Gc{r} = r*ones(numel(L),1);
    end
    X = vertcat(Xc{:});  Y = vertcat(Yc{:});  G = vertcat(Gc{:});
    save(cacheFile, 'X', 'Y', 'G', 'meta');
end
rng(seed);
fprintf('\nTotal beats: %d  (normal %d, abnormal %d)\n', numel(Y), sum(Y==0), sum(Y==1));

%% 3. Feature table: class means
T = array2table([mean(X(Y==0,:))', mean(X(Y==1,:))'], ...
    'VariableNames', {'Normal','Abnormal'}, 'RowNames', featNames);
disp(T);
writetable(T, fullfile(outDir, 'feature_table.csv'), 'WriteRowNames', true);

%% ===== A. Same evaluation as before: random beat-level split =====
% 4. Balance classes by downsampling the majority class
[Xb, Yb] = balanceClasses(X, Y);

% 5. Stratified 70/30 train/test split
cv  = cvpartition(Yb, 'HoldOut', 0.3);
Xtr = Xb(training(cv),:);  Ytr = Yb(training(cv));
Xte = Xb(test(cv),:);      Yte = Yb(test(cv));

% 6. Neural network: ONE hidden layer with 20 neurons
net = makeNet();
fprintf('Input processing: %s\n', strjoin(net.inputs{1}.processFcns, ', '));   % mapminmax is default
net.trainParam.showWindow = true;
Ttr = full(ind2vec(Ytr' + 1));           % one-hot targets, 2 x N
net = train(net, Xtr', Ttr);

% 7. Evaluate on the untouched test set
Ypred = vec2ind(net(Xte'))' - 1;
mA = calcMetrics(Yte, Ypred);
fprintf('\nTest accuracy: %.2f%% on %d beats\n', mA.accuracy, numel(Yte));
printMetrics(mA, 'A. Random beat-level split (balanced test set)');
fprintf('   Note: beats from the same patient are in both train and test, so this is optimistic.\n');

fig = figure;
confusionchart(Yte, Ypred, 'RowSummary', 'row-normalized', ...
    'Title', sprintf('Test accuracy %.2f%%', mA.accuracy));
saveFig(fig, fullfile(outDir, 'confusion_random_split.png'));
save(fullfile(outDir, 'model.mat'), 'net');

results.random_split = mA;

%% ===== B. Stricter: leave-records-out (inter-patient) =====
if runInterPatient
    fprintf('\nB. Inter-patient evaluation (test records never seen in training) ...\n');
    nFolds = 5;
    foldOfRecord = mod(0:numel(records)-1, nFolds) + 1;   % record -> fold
    allTrue = [];  allPred = [];
    folds = struct('test_records', {}, 'metrics', {});

    for f = 1:nFolds
        testRecIdx = find(foldOfRecord == f);
        isTest = ismember(G, testRecIdx);
        [Xt, Yt] = balanceClasses(X(~isTest,:), Y(~isTest));   % balance TRAIN only

        netF = makeNet();
        netF.trainParam.showWindow = false;
        netF.trainParam.showCommandLine = false;
        netF = train(netF, Xt', full(ind2vec(Yt' + 1)));

        yp = vec2ind(netF(X(isTest,:)'))' - 1;                  % test stays unbalanced
        yt = Y(isTest);
        allTrue = [allTrue; yt];  allPred = [allPred; yp];      %#ok<AGROW>

        fm = calcMetrics(yt, yp);
        folds(f).test_records = records(testRecIdx);
        folds(f).metrics = fm;
        fprintf('  fold %d: test records [%s]  acc %.1f%%  sens %.1f%%  spec %.1f%%\n', ...
            f, strjoin(records(testRecIdx), ' '), fm.accuracy, fm.sensitivity, fm.specificity);
    end

    mB = calcMetrics(allTrue, allPred);
    printMetrics(mB, 'B. Inter-patient, pooled over all folds (realistic class mix)');
    fig = figure;
    confusionchart(allTrue, allPred, 'RowSummary', 'row-normalized', ...
        'Title', sprintf('Inter-patient, accuracy %.2f%%', mB.accuracy));
    saveFig(fig, fullfile(outDir, 'confusion_inter_patient.png'));

    results.inter_patient_pooled = mB;
    results.inter_patient_folds  = folds;
end

%% Save metrics
fid = fopen(fullfile(outDir, 'metrics.json'), 'w');
fwrite(fid, jsonencode(results, 'PrettyPrint', true));
fclose(fid);
fprintf('\nDone. Figures, feature_table.csv, metrics.json and model.mat are in ./%s/\n', outDir);


%% ======================= Local functions =======================

function sig = readSignal(rec, lead)
    % Read one channel of a WFDB record as a column vector (mV).
    sig = double(rdsamp(rec, lead));
    sig = sig(:);
end

function [F, L] = extractBeats(filt, ann, type, fs, pre, post, normalSyms, abnormalSyms)
    % One feature row and one label (0 normal, 1 abnormal) per beat.
    keep = ismember(type, [normalSyms abnormalSyms]);   % drop rhythm/noise markers
    ann  = ann(keep);  type = type(keep);
    rr   = diff(ann)/fs;                                % RR intervals in seconds

    n = numel(ann);
    F = nan(n, 9);  L = nan(n,1);
    for k = 2:n-1
        i0 = ann(k) - pre;  i1 = ann(k) + post;
        if i0 < 1 || i1 > numel(filt), continue; end
        w = filt(i0:i1);
        F(k,:) = [mean(w), median(w), std(w), min(w), max(w), ...
                  skewness(w), kurtosis(w), rr(k-1), rr(k)];
        L(k)   = ismember(type(k), abnormalSyms);
    end
    ok = ~isnan(L);
    F = F(ok,:);  L = L(ok);
end

function [Xb, Yb] = balanceClasses(X, Y)
    % Downsample the majority class so both classes are the same size.
    idxN = find(Y==0);  idxA = find(Y==1);
    nMin = min(numel(idxN), numel(idxA));
    sel  = [idxN(randperm(numel(idxN), nMin)); idxA(randperm(numel(idxA), nMin))];
    Xb = X(sel,:);  Yb = Y(sel);
end

function net = makeNet()
    % ONE hidden layer, 20 neurons, softmax output; inputs scaled to [-1,1] by mapminmax.
    net = patternnet(20);
    net.trainParam.epochs      = 300;
    net.divideParam.trainRatio = 0.85;    % validation set for early stopping
    net.divideParam.valRatio   = 0.15;
    net.divideParam.testRatio  = 0;       % a separate held-out test set is used instead
end

function m = calcMetrics(yTrue, yPred)
    % Abnormal (1) is the positive class.
    tp = sum(yTrue==1 & yPred==1);  fn = sum(yTrue==1 & yPred==0);
    fp = sum(yTrue==0 & yPred==1);  tn = sum(yTrue==0 & yPred==0);
    sens = tp/(tp+fn);  spec = tn/(tn+fp);  prec = tp/(tp+fp);
    m.accuracy          = 100*(tp+tn)/(tp+tn+fp+fn);
    m.sensitivity       = 100*sens;
    m.specificity       = 100*spec;
    m.precision         = 100*prec;
    m.balanced_accuracy = 100*mean([sens spec], 'omitnan');
    m.TP = tp;  m.FN = fn;  m.FP = fp;  m.TN = tn;
end

function printMetrics(m, header)
    fprintf('\n%s\n', header);
    fprintf('  Accuracy          : %.2f%%\n', m.accuracy);
    fprintf('  Sensitivity       : %.2f%%   (abnormal beats caught)\n', m.sensitivity);
    fprintf('  Specificity       : %.2f%%   (normal beats left alone)\n', m.specificity);
    fprintf('  Precision         : %.2f%%\n', m.precision);
    fprintf('  Balanced accuracy : %.2f%%\n', m.balanced_accuracy);
    fprintf('  TP=%d  FN=%d  FP=%d  TN=%d\n', m.TP, m.FN, m.FP, m.TN);
end

function saveFig(fig, file)
    % exportgraphics handles confusionchart; fall back to saveas on old releases.
    try
        exportgraphics(fig, file, 'Resolution', 150);
    catch
        saveas(fig, file);
    end
end
