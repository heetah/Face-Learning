function summary = runEMLPScan(matPath, manifestPath)
%RUNEMLPSCAN Compare hidden widths and regularization on the shared five folds.
% Accuracy is stored as a fraction. Each result summarizes five fold values.

methods = ["PCA + MLP", "LDA + MLP"];
fitReducers = {@fitPCA, @fitLDA};
transformReducers = {@transformPCA, @transformLDA};
hiddenUnits = [2, 5, 10, 20, 50];
lambdas = [0, 1e-4, 1e-3, 1e-2];
nFolds = 5;

previousRng = rng;
restoreRng = onCleanup(@() rng(previousRng));
nRuns = nFolds * numel(methods) * numel(hiddenUnits) * numel(lambdas);
foldMetrics = table('Size', [nRuns, 5], ...
    'VariableTypes', {'string', 'double', 'double', 'double', 'double'}, ...
    'VariableNames', {'method', 'hiddenUnits', 'lambda', ...
    'trainAccuracy', 'validationAccuracy'});
row = 0;

for fold = 1:nFolds
    [training, validation] = loadFoldData(matPath, manifestPath, fold);
    for methodIndex = 1:numel(methods)
        reducer = fitReducers{methodIndex}(training.X, training.y);
        trainFeatures = transformReducers{methodIndex}(reducer, training.X);
        validationFeatures = transformReducers{methodIndex}(reducer, validation.X);

        for width = hiddenUnits
            for lambda = lambdas
                rng(2026, 'twister');
                model = fitcnet(trainFeatures, training.y, ...
                    'LayerSizes', width, 'Activations', 'relu', ...
                    'Standardize', true, 'Lambda', lambda, 'IterationLimit', 1000);
                trainLabels = predict(model, trainFeatures);
                validationLabels = predict(model, validationFeatures);

                row = row + 1;
                foldMetrics.method(row) = methods(methodIndex);
                foldMetrics.hiddenUnits(row) = width;
                foldMetrics.lambda(row) = lambda;
                foldMetrics.trainAccuracy(row) = mean(trainLabels == training.y);
                foldMetrics.validationAccuracy(row) = mean(validationLabels == validation.y);
            end
        end
    end
end

summary = groupsummary(foldMetrics, {'method', 'hiddenUnits', 'lambda'}, ...
    {'mean', 'std'}, {'trainAccuracy', 'validationAccuracy'});
end
