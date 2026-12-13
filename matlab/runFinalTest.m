function results = runFinalTest(trainMatPath, testMatPath, outputFolder, options)
%RUNFINALTEST Refit the four methods on all 200 training rows, then score the test set.
%   RESULTS = RUNFINALTEST(TRAINMATPATH, TESTMATPATH, OUTPUTFOLDER) fits each
%   reducer and classifier on train_dataset.mat only, applies the fitted
%   models to test_dataset.mat, and writes one result set to OUTPUTFOLDER,
%   a new folder inside the team's approved private location.
%
%   Test rows never enter any fit. Test labels are read only after every
%   prediction is made, and are used only to compute metrics. An unlabeled
%   test package (every y undefined) still gets per-image predictions and
%   scores; accuracy, AUC, confusion counts and ROC files are then omitted.
%
%   Outputs (in OUTPUTFOLDER):
%     final_test_summary.csv  aggregate metrics per method (shareable after review)
%     test_roc_curves.csv     ROC points per method
%     test_roc.png            four ROC curves on one chart
%     final_run_config.json   settings, versions and input hashes (no paths)
%     test_confusion.csv      confusion counts and per-class sensitivity (PRIVATE)
%     test_predictions.csv    per-image predictions (PRIVATE)
%     final_models.mat        fitted reducers and classifiers (PRIVATE)
%
%   Options:
%     'PCARetainedVariance'  percent of training variance PCA keeps (default 95, v2)
%     'PCAMLPAugmentation'   "none" (default) | "flip". With "flip", PCA + MLP
%                            (and only that method) refits its own PCA and MLP on
%                            the 200 training rows plus their left-right mirrors
%                            (400 rows). The other three methods always use the
%                            200 original rows. Test rows are never augmented.
%                            runProject.m uses "flip", the adopted final model.
%     'AugmentPath'          train_augment.mat built by prepareAugmentation from
%                            this exact train_dataset.mat (needed for "flip")

arguments
    trainMatPath (1,1) string
    testMatPath (1,1) string
    outputFolder (1,1) string
    options.GitCommit (1,1) string = ""
    options.WriteROCPlot (1,1) logical = true
    options.PCARetainedVariance (1,1) double {mustBeReal, mustBeFinite, mustBePositive, ...
        mustBeLessThanOrEqual(options.PCARetainedVariance, 100)} = 95
    options.PCAMLPAugmentation (1,1) string {mustBeMember(options.PCAMLPAugmentation, ...
        ["none", "flip"])} = "none"
    options.AugmentPath (1,1) string = ""
end

[parentFolder, outputFolder] = outputLocation(outputFolder);
if ismissing(options.GitCommit) || (strlength(options.GitCommit) > 0 && ...
        isempty(regexp(options.GitCommit, '^[0-9a-fA-F]{7,40}$', 'once')))
    error('FaceLab:Final:InvalidGitCommit', 'GitCommit must be a Git revision hash.');
end

classOrder = ["man"; "woman"];
methodOrder = ["PCA + Bayes"; "LDA + Bayes"; "PCA + MLP"; "LDA + MLP"];
train = loadPackage(trainMatPath);
validateTrainDataset(train.X, train.y, train.sampleID, train.groupID);
test = loadPackage(testMatPath);
hasLabels = validateTestDataset(test);
if ~isequal(train.preprocessSpec, test.preprocessSpec)
    error('FaceLab:Final:PreprocessMismatch', ...
        'Training and test packages must use the same preprocessSpec.');
end
config = runConfig(trainMatPath, testMatPath, options.GitCommit, methodOrder, classOrder);
config.testLabelsAvailable = hasLabels;
config.pca = pcaConfig(options.PCARetainedVariance);
augment = loadFlip(options, trainMatPath, train.sampleID);
config.augmentation = struct('pcaMlpTraining', options.PCAMLPAugmentation, ...
    'otherMethods', 'none', 'test', 'none', 'augmentSha256', augment.sha256, ...
    'spec', augment.spec);

previousRng = rng;
restoreRng = onCleanup(@() rng(previousRng));
yTrain = train.y(:);
% Training set 1 is the 200 original rows; set 2 adds their mirrors (PCA + MLP only).
trainSets = struct('X', {train.X}, 'y', {yTrain});
if options.PCAMLPAugmentation == "flip"
    trainSets(2) = struct('X', [train.X; augment.Xflip], 'y', [yTrain; yTrain]);
end
reducers = ["PCA", "LDA"];
fitReducers = {@(X, y) fitPCA(X, y, 'RetainedVariance', options.PCARetainedVariance), ...
    @fitLDA};
transformReducers = {@transformPCA, @transformLDA};
classifiers = ["Bayes", "MLP"];
outcome = cell(numel(methodOrder), 1);
models = struct('method', cell(numel(methodOrder), 1), 'reducer', [], 'classifier', []);
reductions = cell(numel(reducers), numel(trainSets));

for r = 1:numel(reducers)
    for c = 1:numel(classifiers)
        method = reducers(r) + " + " + classifiers(c);
        k = find(methodOrder == method);
        s = 1;
        if method == "PCA + MLP" && options.PCAMLPAugmentation == "flip"
            s = 2;
        end
        if isempty(reductions{r, s})
            reductions{r, s} = reduce(fitReducers{r}, transformReducers{r}, ...
                trainSets(s), test.X);
        end
        red = reductions{r, s};
        try
            [classifier, labels, scores, fitSeconds, predictSeconds, numParameters] = ...
                classify(classifiers(c), red.trainFeatures, trainSets(s).y, ...
                red.testFeatures, classOrder);
        catch cause
            failure = MException('FaceLab:Final:PipelineFailed', ...
                'Final test failed for %s.', char(method));
            throw(addCause(failure, cause));
        end
        outcome{k} = struct('method', method, 'nTrain', numel(trainSets(s).y), ...
            'featureDim', size(red.trainFeatures, 2), ...
            'numParameters', numParameters, 'labels', labels, 'scores', scores, ...
            'trainSeconds', red.fitSeconds + red.trainTransformSeconds + fitSeconds, ...
            'inferenceSeconds', red.testTransformSeconds + predictSeconds);
        models(k) = struct('method', method, 'reducer', red.reducer, 'classifier', classifier);
    end
end

% Labels are consulted only here, after every prediction already exists.
[summary, confusion, predictions, rocCurves] = scoreAll(outcome, test, hasLabels);

if ~strcmp(config.trainDataSha256, sha256File(trainMatPath)) || ...
        ~strcmp(config.testDataSha256, sha256File(testMatPath))
    error('FaceLab:Final:InputChanged', 'An input file changed during the final test.');
end

results = struct('summary', summary, 'confusion', confusion, 'testPredictions', predictions, ...
    'rocCurves', rocCurves, 'runConfig', config);
writeResults(parentFolder, outputFolder, results, models, ...
    options.WriteROCPlot && hasLabels, hasLabels);
end

function red = reduce(fitReducer, transformReducer, trainSet, testX)
started = tic;
red.reducer = fitReducer(trainSet.X, trainSet.y);
red.fitSeconds = toc(started);
started = tic;
red.trainFeatures = transformReducer(red.reducer, trainSet.X);
red.trainTransformSeconds = toc(started);
started = tic;
red.testFeatures = transformReducer(red.reducer, testX);
red.testTransformSeconds = toc(started);
end

function augment = loadFlip(options, trainMatPath, sampleID)
augment = struct('sha256', "", 'spec', struct(), 'Xflip', []);
if options.PCAMLPAugmentation == "none"
    return;
end
if strlength(options.AugmentPath) == 0 || ~isfile(options.AugmentPath)
    error('FaceLab:Final:MissingAugmentation', ...
        'PCAMLPAugmentation "flip" needs AugmentPath pointing to train_augment.mat.');
end
A = load(char(options.AugmentPath));
required = {'Xflip', 'sampleID', 'augmentSpec', 'trainDataSha256'};
if ~all(isfield(A, required)) || ~isequal(string(A.sampleID(:)), string(sampleID(:))) || ...
        ~strcmp(A.trainDataSha256, sha256File(trainMatPath)) || ...
        ~isequal(size(A.Xflip), [numel(sampleID), 1024]) || any(~isfinite(A.Xflip(:)))
    error('FaceLab:Final:AugmentationMismatch', ...
        'train_augment.mat must be built from this exact train_dataset.mat.');
end
augment.sha256 = sha256File(options.AugmentPath);
augment.spec = A.augmentSpec;
augment.Xflip = A.Xflip;
end

function S = loadPackage(matPath)
if ~isfile(matPath)
    error('FaceLab:Final:MissingPackage', 'Data package not found.');
end
S = load(char(matPath));
required = {'X', 'y', 'sampleID', 'groupID', 'preprocessSpec'};
missing = required(~isfield(S, required));
if ~isempty(missing)
    error('FaceLab:Final:MissingVariables', ...
        'MAT file is missing required variables: %s.', strjoin(missing, ', '));
end
end

function hasLabels = validateTestDataset(S)
if ~isa(S.X, 'double') || ~isreal(S.X) || ~isequal(size(S.X), [100, 1024]) || ...
        any(~isfinite(S.X(:))) || any(S.X(:) < 0 | S.X(:) > 1)
    error('FaceLab:Final:InvalidTestX', ...
        'Test X must be a real 100-by-1024 double matrix with values in [0, 1].');
end
y = S.y;
if ~iscategorical(y) || numel(y) ~= 100 || ...
        ~isequal(sort(string(categories(y))), ["man"; "woman"])
    error('FaceLab:Final:InvalidTestY', ...
        'Test y must be 100 categorical values with categories man and woman.');
end
% All undefined means an unlabeled package; partly undefined is an error.
hasLabels = ~all(isundefined(y));
if hasLabels && any(isundefined(y))
    error('FaceLab:Final:InvalidTestY', 'Test labels must be all defined or all undefined.');
end
if hasLabels && (sum(y == "man") ~= 50 || sum(y == "woman") ~= 50)
    error('FaceLab:Final:InvalidTestBalance', 'Expected 50 man and 50 woman test rows.');
end
ids = string(S.sampleID(:));
if numel(ids) ~= 100 || any(ismissing(ids)) || numel(unique(ids)) ~= 100
    error('FaceLab:Final:InvalidTestID', 'Test sampleID must hold 100 unique values.');
end
end

function [model, labels, scores, fitSeconds, predictSeconds, numParameters] = ...
        classify(classifier, trainFeatures, yTrain, testFeatures, classOrder)
if classifier == "Bayes"
    started = tic;
    model = fitBayes(trainFeatures, yTrain);
    fitSeconds = toc(started);
    started = tic;
    [labels, scores, names] = predictBayes(model, testFeatures);
    predictSeconds = toc(started);
    numParameters = sum(cellfun(@numel, model.DistributionParameters), 'all');
else
    started = tic;
    [model, info] = fitMLP(trainFeatures, yTrain);
    fitSeconds = toc(started);
    started = tic;
    [labels, scores, names] = predictMLP(model, testFeatures);
    predictSeconds = toc(started);
    numParameters = info.numParameters;
end
names = string(names(:));
labels = string(labels(:));
nTest = size(testFeatures, 1);
if ~isequal(sort(names), classOrder) || ~isequal(size(scores), [nTest, 2]) || ...
        ~isreal(scores) || any(~isfinite(scores), 'all') || ...
        numel(labels) ~= nTest || any(~ismember(labels, classOrder))
    error('FaceLab:Final:InvalidPredictions', 'Invalid labels, scores, or score-column names.');
end
[~, columns] = ismember(classOrder, names);
scores = scores(:, columns);
end

function [summary, confusion, predictions, rocCurves] = scoreAll(outcome, test, hasLabels)
if ~hasLabels
    [summary, confusion, predictions, rocCurves] = predictionsOnly(outcome, test);
    return;
end
truth = string(test.y(:));
actualWoman = truth == "woman";
nTest = numel(truth);
rows = cell(numel(outcome), 1);
predictionRows = cell(numel(outcome), 1);
rocRows = cell(numel(outcome), 1);
for k = 1:numel(outcome)
    o = outcome{k};
    predictedWoman = o.labels == "woman";
    tn = sum(~actualWoman & ~predictedWoman);
    fp = sum(~actualWoman & predictedWoman);
    fn = sum(actualWoman & ~predictedWoman);
    tp = sum(actualWoman & predictedWoman);
    sensitivityMan = tn / (tn + fp);
    sensitivityWoman = tp / (tp + fn);
    [fpr, tpr, threshold, auc] = perfcurve(actualWoman, o.scores(:, 2), true);
    rows{k} = struct('method', o.method, 'nTrain', o.nTrain, 'nTest', nTest, ...
        'tn', tn, 'fp', fp, 'fn', fn, 'tp', tp, 'accuracy', (tn + tp) / nTest, ...
        'balancedAccuracy', (sensitivityMan + sensitivityWoman) / 2, ...
        'sensitivityMan', sensitivityMan, 'sensitivityWoman', sensitivityWoman, ...
        'AUC', auc, 'featureDim', o.featureDim, 'numParameters', o.numParameters, ...
        'trainSeconds', o.trainSeconds, 'inferenceSeconds', o.inferenceSeconds);
    predictionRows{k} = predictionTable(o, test, truth);
    rocRows{k} = table(repmat(o.method, numel(fpr), 1), fpr, tpr, threshold, ...
        'VariableNames', {'method', 'fpr', 'tpr', 'threshold'});
end
full = struct2table(vertcat(rows{:}));
% The shareable summary holds aggregate metrics only; confusion details stay private.
summary = full(:, {'method', 'nTrain', 'nTest', 'accuracy', 'balancedAccuracy', 'AUC', ...
    'featureDim', 'numParameters', 'trainSeconds', 'inferenceSeconds'});
confusion = full(:, {'method', 'tn', 'fp', 'fn', 'tp', 'sensitivityMan', 'sensitivityWoman'});
predictions = vertcat(predictionRows{:});
rocCurves = vertcat(rocRows{:});
end

function [summary, confusion, predictions, rocCurves] = predictionsOnly(outcome, test)
nTest = size(test.X, 1);
rows = cell(numel(outcome), 1);
predictionRows = cell(numel(outcome), 1);
for k = 1:numel(outcome)
    o = outcome{k};
    rows{k} = struct('method', o.method, 'nTrain', o.nTrain, 'nTest', nTest, ...
        'accuracy', NaN, 'balancedAccuracy', NaN, 'AUC', NaN, ...
        'featureDim', o.featureDim, 'numParameters', o.numParameters, ...
        'trainSeconds', o.trainSeconds, 'inferenceSeconds', o.inferenceSeconds);
    predictionRows{k} = predictionTable(o, test, repmat(missing, nTest, 1));
end
summary = struct2table(vertcat(rows{:}));
confusion = table();
predictions = vertcat(predictionRows{:});
rocCurves = table();
end

function T = predictionTable(o, test, truth)
nTest = numel(o.labels);
T = table(repmat(o.method, nTest, 1), string(test.sampleID(:)), ...
    string(truth(:)), o.labels, o.scores(:, 1), o.scores(:, 2), 'VariableNames', ...
    {'method', 'sampleID', 'yTrue', 'yPred', 'score_man', 'score_woman'});
if isfield(test, 'sourceFile')
    % Private: lets the demo show which file each score belongs to.
    T.sourceFile = string(test.sourceFile(:));
end
end

function [parentFolder, outputFolder] = outputLocation(outputFolder)
if ismissing(outputFolder) || strlength(strtrim(outputFolder)) == 0
    error('FaceLab:Final:OutputRequired', 'Specify a new private output folder.');
end
[parentFolder, name, extension] = fileparts(outputFolder);
if strlength(parentFolder) == 0
    parentFolder = string(pwd);
end
outputFolder = fullfile(parentFolder, name + extension);
if isfolder(outputFolder) || isfile(outputFolder)
    error('FaceLab:Final:OutputExists', 'Choose a new output folder for this run.');
end
if ~isfolder(parentFolder)
    error('FaceLab:Final:OutputParentMissing', 'The output parent folder must exist.');
end
end

function pca = pcaConfig(retainedVariance)
if retainedVariance < 100
    rule = sprintf(['smallest q whose cumulative explained variance on all 200 training ' ...
        'rows reaches %g%%, capped at the rank of the centered training matrix'], retainedVariance);
    tag = 'v2';
else
    rule = 'rank of centered training matrix';
    tag = 'v1';
end
pca = struct('pipelineVersion', tag, 'retainedVariancePercent', retainedVariance, ...
    'dimensionRule', rule);
end

function config = runConfig(trainMatPath, testMatPath, gitCommit, methods, classOrder)
config = struct('gitCommit', gitCommit, 'matlabRelease', version('-release'), ...
    'matlabVersion', version, 'platform', computer, 'toolboxes', ver, ...
    'dataContractVersion', '1.1', 'projectSpecificationVersion', '2.1', ...
    'evaluation', 'Fit on all 200 training rows; predict the 100 official test rows once.', ...
    'positiveClass', 'woman', 'scoreColumnOrder', classOrder, 'methods', methods);
config.trainDataSha256 = sha256File(trainMatPath);
config.testDataSha256 = sha256File(testMatPath);
config.lda = struct('outputDimension', 1, 'solver', 'SVD Moore-Penrose minimum norm');
config.bayes = struct('distribution', 'normal', 'prior', 'empirical');
config.mlp = struct('hiddenUnits', 10, 'activation', 'relu', 'standardize', true, ...
    'lambda', 0, 'iterationLimit', 1000, 'rngSeed', 2026);
config.timing = struct('trainSeconds', 'Reducer fit + training transform + classifier fit (200 rows)', ...
    'inferenceSeconds', 'Test transform + classifier predict for all 100 test rows', ...
    'scope', 'Wall-clock seconds; excludes data loading, metric computation and output');
for name = ["runFinalTest", "validateTrainDataset", "fitPCA", "transformPCA", ...
        "fitLDA", "transformLDA", "fitBayes", "predictBayes", "fitMLP", "predictMLP"]
    source = which(char(name));
    if isempty(source)
        error('FaceLab:Final:MissingModule', 'Missing MATLAB module %s.', char(name));
    end
    config.codeSha256.(char(name)) = sha256File(source);
end
end

function writeResults(parentFolder, outputFolder, results, finalModels, writePlot, hasLabels)
staging = tempname(char(parentFolder));
[ok, message] = mkdir(staging);
if ~ok
    error('FaceLab:Final:OutputFailed', '%s', message);
end
removeStaging = onCleanup(@() cleanupStaging(staging));
writetable(results.summary, fullfile(staging, 'final_test_summary.csv'));
writetable(results.testPredictions, fullfile(staging, 'test_predictions.csv'));
if hasLabels
    writetable(results.confusion, fullfile(staging, 'test_confusion.csv'));
    writetable(results.rocCurves, fullfile(staging, 'test_roc_curves.csv'));
end
writelines(string(jsonencode(results.runConfig, 'PrettyPrint', true)), ...
    fullfile(staging, 'final_run_config.json'));
save(fullfile(staging, 'final_models.mat'), 'finalModels');
if writePlot
    plotROC(results.rocCurves, results.summary, fullfile(staging, 'test_roc.png'));
end
if isfolder(outputFolder) || isfile(outputFolder)
    error('FaceLab:Final:OutputExists', 'Choose a new output folder for this run.');
end
[ok, message] = movefile(staging, char(outputFolder));
if ~ok
    error('FaceLab:Final:OutputFailed', '%s', message);
end
end

function cleanupStaging(staging)
if isfolder(staging)
    rmdir(staging, 's');
end
end

function plotROC(curves, summary, outputFile)
fig = figure('Visible', 'off', 'Color', 'white', 'Position', [100 100 720 620]);
closeFigure = onCleanup(@() close(fig));
ax = axes(fig);
hold(ax, 'on');
plot(ax, [0 1], [0 1], ':', 'Color', [0.5 0.5 0.5], 'HandleVisibility', 'off');
for k = 1:height(summary)
    data = curves(curves.method == summary.method(k), :);
    plot(ax, data.fpr, data.tpr, 'LineWidth', 1.5, 'DisplayName', ...
        sprintf('%s (AUC %.4f)', char(summary.method(k)), summary.AUC(k)));
end
grid(ax, 'on');
axis(ax, 'square');
xlim(ax, [0 1]);
ylim(ax, [0 1]);
xlabel(ax, 'False positive rate');
ylabel(ax, 'True positive rate');
title(ax, 'Independent test set ROC | positive class: woman', 'Interpreter', 'none');
legend(ax, 'Location', 'southeast', 'Interpreter', 'none');
exportgraphics(ax, outputFile, 'Resolution', 180);
end
