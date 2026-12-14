function tests = testEMLPExperiments
tests = functiontests(localfunctions);
end

function setup(testCase)
original = path;
testCase.addTeardown(@path, original);
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'matlab'));
end

function testFullScanCoversEverySetting(testCase)
[matPath, manifestPath] = syntheticFiles(testCase);
summary = runEMLPScan(matPath, manifestPath);
testCase.verifyEqual(height(summary), 40);
testCase.verifyEqual(summary.GroupCount, repmat(5, 40, 1));
testCase.verifyEqual(sort(unique(summary.method)), ["LDA + MLP"; "PCA + MLP"]);
testCase.verifyEqual(unique(summary.hiddenUnits), [2; 5; 10; 20; 50]);
testCase.verifyEqual(unique(summary.lambda), [0; 1e-4; 1e-3; 1e-2]);
verifyAccuracy(testCase, summary);
end

function testLossComparisonReportsBothObjectives(testCase)
testCase.assumeTrue(~isempty(which('trainnet')), 'Deep Learning Toolbox required.');
[matPath, manifestPath] = syntheticFiles(testCase);
summary = runEMLPLossComparison(matPath, manifestPath, [2, 2]);
testCase.verifyEqual(height(summary), 4);
testCase.verifyEqual(summary.GroupCount, repmat(5, 4, 1));
testCase.verifyEqual(sort(unique(summary.method)), ["LDA + MLP"; "PCA + MLP"]);
testCase.verifyEqual(sort(unique(summary.loss)), ["crossentropy"; "mse"]);
testCase.verifyTrue(all(isfinite(summary.mean_validationNegLogP)));
testCase.verifyTrue(all(isfinite(summary.mean_validationMSE)));
testCase.verifyEqual(summary.mean_validationWeightedNegLogP, ...
    2 * summary.mean_validationNegLogP, 'AbsTol', 1e-12);
verifyAccuracy(testCase, summary);
end

function verifyAccuracy(testCase, summary)
accuracy = [summary.mean_trainAccuracy, summary.mean_validationAccuracy];
testCase.verifyTrue(all(isfinite(accuracy), 'all'));
testCase.verifyTrue(all(accuracy >= 0 & accuracy <= 1, 'all'));
end

function [matPath, manifestPath] = syntheticFiles(testCase)
folder = tempname;
mkdir(folder);
testCase.addTeardown(@rmdir, folder, 's');
labels = [repmat("man", 100, 1); repmat("woman", 100, 1)];
y = categorical(labels, ["man", "woman"]);
sampleID = compose("synthetic-%03d", (1:200).');
groupID = labels + "-" + string(repmat(repelem((1:50).', 2), 2, 1));
sample = (1:200).';
X = zeros(200, 1024);
X(:, 1) = 0.3 + 0.3 * (labels == "woman") + 0.1 * sin(sample);
X(:, 2) = 0.4 + 0.1 * cos(sample);
X(:, 3) = sample / 200;
preprocessSpec = struct('gridSize', [32, 32]);

matPath = fullfile(folder, 'train_dataset.mat');
manifestPath = fullfile(folder, 'fold_manifest.csv');
manifest = createFoldManifest(X, y, sampleID, groupID);
save(matPath, 'X', 'y', 'sampleID', 'groupID', 'preprocessSpec');
writetable(manifest, manifestPath);
end
