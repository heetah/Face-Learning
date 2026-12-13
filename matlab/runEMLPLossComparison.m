function summary = runEMLPLossComparison(matPath, manifestPath, classWeights)
%RUNEMLPLOSSCOMPARISON Compare losses using identical trainnet architectures.
% classWeights order is [man, woman]. They affect the reported weighted
% negative log probability only. The default reports the unweighted case.

arguments
    matPath (1,1) string
    manifestPath (1,1) string
    classWeights (1,2) double {mustBeFinite, mustBePositive} = [1, 1]
end

assert(~isempty(which('trainnet')), 'FaceLab:E:MissingTrainnet', ...
    'The loss comparison requires Deep Learning Toolbox.');
classes = ["man", "woman"];
methods = ["PCA + MLP", "LDA + MLP"];
fitReducers = {@fitPCA, @fitLDA};
transformReducers = {@transformPCA, @transformLDA};
lossNames = ["crossentropy", "mse"];
options = trainingOptions("lbfgs", ...
    MaxIterations=1000, L2Regularization=0, ExecutionEnvironment="cpu", ...
    InputDataFormats="BC", TargetDataFormats="BC", Verbose=false);

previousRng = rng;
restoreRng = onCleanup(@() rng(previousRng));
nFolds = 5;
nRuns = nFolds * numel(methods) * numel(lossNames);
foldMetrics = table('Size', [nRuns, 7], ...
    'VariableTypes', {'string', 'string', 'double', 'double', 'double', 'double', 'double'}, ...
    'VariableNames', {'method', 'loss', 'trainAccuracy', 'validationAccuracy', ...
    'validationNegLogP', 'validationMSE', 'validationWeightedNegLogP'});
row = 0;

for fold = 1:nFolds
    [training, validation] = loadFoldData(matPath, manifestPath, fold);
    trainTargets = single(string(training.y) == classes);
    validTargets = string(validation.y) == classes;
    [~, trainTrueColumns] = max(trainTargets, [], 2);
    [~, validTrueColumns] = max(validTargets, [], 2);
    validRows = (1:size(validTargets, 1)).';
    sampleWeights = double(validTargets) * classWeights.';

    for methodIndex = 1:numel(methods)
        reducer = fitReducers{methodIndex}(training.X, training.y);
        trainFeatures = transformReducers{methodIndex}(reducer, training.X);
        validFeatures = transformReducers{methodIndex}(reducer, validation.X);
        center = mean(trainFeatures, 1);
        scale = std(trainFeatures, 0, 1);
        scale(scale == 0) = 1;
        trainFeatures = single((trainFeatures - center) ./ scale);
        validFeatures = single((validFeatures - center) ./ scale);

        layers = [
            featureInputLayer(size(trainFeatures, 2), Normalization="none")
            fullyConnectedLayer(10)
            reluLayer
            fullyConnectedLayer(2)
            softmaxLayer
        ];
        for loss = lossNames
            rng(2026, 'twister');
            initialNetwork = dlnetwork(layers);
            if loss == "crossentropy"
                objective = @crossentropy;
            else
                objective = @oneHotMSE;
            end
            net = trainnet(trainFeatures, trainTargets, initialNetwork, objective, options);
            trainScores = predictProbabilities(net, trainFeatures);
            validScores = predictProbabilities(net, validFeatures);
            [~, trainLabels] = max(trainScores, [], 2);
            [~, validLabels] = max(validScores, [], 2);
            trueIndex = sub2ind(size(validScores), validRows, validTrueColumns);
            trueProbabilities = validScores(trueIndex);
            negLogP = -log(max(trueProbabilities, double(realmin('single'))));

            row = row + 1;
            foldMetrics.method(row) = methods(methodIndex);
            foldMetrics.loss(row) = loss;
            foldMetrics.trainAccuracy(row) = mean(trainLabels == trainTrueColumns);
            foldMetrics.validationAccuracy(row) = mean(validLabels == validTrueColumns);
            foldMetrics.validationNegLogP(row) = mean(negLogP);
            foldMetrics.validationMSE(row) = mean((validScores - validTargets).^2, 'all');
            foldMetrics.validationWeightedNegLogP(row) = mean(sampleWeights .* negLogP);
        end
    end
end

summary = groupsummary(foldMetrics, {'method', 'loss'}, {'mean', 'std'}, ...
    {'trainAccuracy', 'validationAccuracy', 'validationNegLogP', ...
    'validationMSE', 'validationWeightedNegLogP'});
summary.weightMan = repmat(classWeights(1), height(summary), 1);
summary.weightWoman = repmat(classWeights(2), height(summary), 1);
end

function loss = oneHotMSE(probabilities, targets)
loss = mean((probabilities - targets).^2, 'all');
end

function scores = predictProbabilities(net, features)
scores = double(extractdata(predict(net, dlarray(features.', 'CB')))).';
assert(isequal(size(scores), [size(features, 1), 2]) && ...
    all(isfinite(scores), 'all') && all(scores >= 0 & scores <= 1, 'all') && ...
    all(abs(sum(scores, 2) - 1) <= 1e-5), ...
    'FaceLab:E:InvalidProbabilities', 'Expected two finite softmax scores per row.');
end
