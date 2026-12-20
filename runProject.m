%% Face-Learning main entry
% Run section by section (Ctrl+Enter) in MATLAB with Current Folder set to the
% repository root. Pick image folders directly; every generated file goes to a
% private output folder that is git-ignored (e.g. train/) or outside the repository.
%
%   Section 1  Training: set the training image folder (200 PNGs). The program
%              builds the feature package and the shared five folds, then runs
%              five-fold cross-validation of the four methods twice: normal, and
%              flip (each training fold plus its left-right mirrors; validation
%              images stay original). Both summaries are printed.
%   Section 2  Testing: set the test image folder (100 images). The program
%              refits the four methods on all 200 training images and scores
%              the test images once (PCA + MLP is trained on the 200 images plus
%              their left-right mirrors, the adopted final model). Labels come from filenames that start with
%              man/woman, or from an optional label CSV. Without labels it still
%              writes per-image predictions and scores.

clear
clc
repoRoot = pwd;
addpath(fullfile(repoRoot, 'matlab'), '-begin')
assert(~isempty(which('fitcnb')) && ~isempty(which('fitcnet')) && ...
       ~isempty(which('perfcurve')), ...
       'This MATLAB session must provide fitcnb, fitcnet, and perfcurve.');

%% 1. Training: five-fold cross-validation
trainRoot = uigetdir(repoRoot, 'Select the training image folder (200 PNGs)');
assert(~isequal(trainRoot, 0), 'No training folder selected.');
privateFolder = uigetdir(repoRoot, 'Select a private output folder (git-ignored or outside the repo)');
assert(~isequal(privateFolder, 0), 'No output folder selected.');
checkPrivateFolder(privateFolder, repoRoot);

trainPackage = prepareData(trainRoot, privateFolder);
trainMatPath = fullfile(trainPackage, 'train_dataset.mat');
[~, ~, foldPaths] = prepareFHandoff(trainMatPath);

cvColumns = {'method', 'accuracyMean', 'accuracySD', 'AUCMean', 'AUCSD', ...
    'featureDimMax', 'numParametersMax', 'trainSecondsMean', 'inferenceSecondsMean'};

cvOutput = tempname(privateFolder);
cvResults = runCV(trainMatPath, foldPaths.manifest, cvOutput);

% Same folds again, with each training fold's left-right mirrors added.
% Mirrors come only from that fold's training rows; validation stays original.
augmentPath = prepareAugmentation(trainRoot, trainPackage);
cvFlipOutput = tempname(privateFolder);
cvFlipResults = runCV(trainMatPath, foldPaths.manifest, cvFlipOutput, ...
    'Augmentation', "flip", 'AugmentPath', augmentPath);

fprintf('\nFive-fold CV, normal (160 training images per fold):\n');
disp(cvResults.summaryMetrics(:, cvColumns))
fprintf(['Five-fold CV, flip (320 training images per fold, validation original;\n' ...
    'the final model adopts flip for PCA + MLP only):\n']);
disp(cvFlipResults.summaryMetrics(:, cvColumns))
fprintf('Cross-validation results (normal): %s\n', cvOutput);
fprintf('Cross-validation results (flip):   %s\n', cvFlipOutput);

%% 2. Testing: final models on the independent test set
if ~exist('repoRoot', 'var')
    repoRoot = pwd;
    addpath(fullfile(repoRoot, 'matlab'), '-begin')
end
if ~exist('privateFolder', 'var')
    privateFolder = uigetdir(repoRoot, 'Select a private output folder (git-ignored or outside the repo)');
    assert(~isequal(privateFolder, 0), 'No output folder selected.');
    checkPrivateFolder(privateFolder, repoRoot);
end
if ~exist('trainMatPath', 'var')
    trainRoot = uigetdir(repoRoot, 'Select the training image folder (200 PNGs)');
    assert(~isequal(trainRoot, 0), 'No training folder selected.');
    trainPackage = prepareData(trainRoot, privateFolder);
    trainMatPath = fullfile(trainPackage, 'train_dataset.mat');
end

testRoot = uigetdir(repoRoot, 'Select the test image folder (100 images)');
assert(~isequal(testRoot, 0), 'No test folder selected.');
testPackage = prepareTestData(testRoot, privateFolder);
testMatPath = fullfile(testPackage, 'test_dataset.mat');
testInfo = load(testMatPath, 'y');
if all(isundefined(testInfo.y))
    choice = questdlg(['The test filenames carry no man/woman labels. ' ...
        'Select a label CSV (sourceFile, label) to compute accuracy and AUC?'], ...
        'Test labels', 'Select CSV', 'Scores only', 'Select CSV');
    if strcmp(choice, 'Select CSV')
        [name, folder] = uigetfile('*.csv', 'Select the test label CSV');
        if ~isequal(name, 0)
            testPackage = prepareTestData(testRoot, fullfile(folder, name), privateFolder);
            testMatPath = fullfile(testPackage, 'test_dataset.mat');
        end
    end
end

% Adopted final model (spec v2.1): PCA + MLP adds the mirrored training images.
% The mirrors come from the training PNGs; test images are never augmented.
% Section 1 already built them next to trainMatPath; rebuild only if missing.
if ~exist('augmentPath', 'var') || ~isfile(augmentPath) || ...
        ~strcmp(fileparts(augmentPath), fileparts(trainMatPath))
    if ~exist('trainRoot', 'var')
        trainRoot = uigetdir(repoRoot, 'Select the training image folder (200 PNGs)');
        assert(~isequal(trainRoot, 0), 'No training folder selected.');
    end
    augmentPath = prepareAugmentation(trainRoot, fileparts(trainMatPath));
end

testOutput = tempname(privateFolder);
testResults = runFinalTest(trainMatPath, testMatPath, testOutput, ...
    'PCAMLPAugmentation', "flip", 'AugmentPath', augmentPath);
disp(testResults.summary(:, {'method', 'accuracy', 'AUC', 'featureDim', ...
    'numParameters', 'trainSeconds', 'inferenceSeconds'}))
rocFile = fullfile(testOutput, 'test_roc.png');
if isfile(rocFile)
    figure('Name', 'Independent test set ROC');
    imshow(imread(rocFile));
end
fprintf('Final test results: %s\n', testOutput);
