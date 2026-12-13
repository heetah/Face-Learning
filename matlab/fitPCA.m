function model = fitPCA(Xtrain, ytrain, options)
%FITPCA Fit train-only PCA according to project specification v2.0.
% Xtrain: N-by-D finite double, with one observation per row.
% ytrain: required N-element categorical labels, matching the LDA argument order.
% Labels are validated but never used to compute the PCA model.
% model.mu: 1-by-D; model.w: D-by-q.
% Optional name-value arguments (give at most one of them):
%   'NumComponents'     fixed q, capped at the numerical rank. Inf (default)
%                       keeps every direction (v1: q = rank). The v2 pipeline
%                       uses 52 (runCV and runFinalTest pass it).
%   'RetainedVariance'  percent of total training variance to keep, in (0, 100].
%                       100 (default, v1 rule): q = rank(Xtrain-model.mu).
%                       Below 100 (studies only): q is the smallest number of
%                       leading directions whose cumulative explained variance
%                       reaches the threshold, capped at the numerical rank.
% The threshold is fixed in advance and computed from this training fold only;
% no validation rows, standardization, or score-based tuning are used.
% Uses base MATLAB SVD only; no Statistics toolbox is required.
arguments
    Xtrain
    ytrain
    options.RetainedVariance (1,1) double {mustBeReal, mustBeFinite, ...
        mustBePositive, mustBeLessThanOrEqual(options.RetainedVariance, 100)} = 100
    options.NumComponents (1,1) double {mustBePositive, mustBeNonNan} = Inf
end
if isfinite(options.NumComponents) && options.NumComponents ~= round(options.NumComponents)
    error('FaceLab:PCA:InvalidNumComponents', 'NumComponents must be a positive integer or Inf.');
end
if isfinite(options.NumComponents) && options.RetainedVariance < 100
    error('FaceLab:PCA:ConflictingRules', 'Give NumComponents or RetainedVariance, not both.');
end
validateattributes(Xtrain, {'double'}, ...
    {'2d', 'real', 'finite', 'nonempty', 'nonsparse'}, mfilename, 'Xtrain');
if size(Xtrain, 1) < 2
    error('FaceLab:PCA:TooFewRows', 'PCA requires at least two training rows.');
end
if ~iscategorical(ytrain) || ~isvector(ytrain) || ...
        numel(ytrain) ~= size(Xtrain, 1) || any(isundefined(ytrain(:)))
    error('FaceLab:PCA:InvalidLabels', ...
        'ytrain must contain one defined categorical label per training row.');
end
started = tic;
mu = mean(Xtrain, 1);
A = Xtrain - mu;
q = rank(A); % MATLAB default tolerance; do not add a custom cutoff.
rankTolerance = max(size(A)) * eps(norm(A));
if q == 0
    error('FaceLab:PCA:ZeroRank', 'Centered training data have zero numerical rank.');
end
% A = U*S*V'; right singular vectors are PCA directions.
[~, S, coeff] = svd(A, 'econ');
singularValues = diag(S);
latent = singularValues.^2 / (size(Xtrain, 1) - 1);
explained = 100 * singularValues.^2 / sum(singularValues.^2);
numericalRank = q;
if isfinite(options.NumComponents)
    q = min(options.NumComponents, numericalRank);
    qRule = sprintf('fixed q = %d, capped at rank(A)', options.NumComponents);
elseif options.RetainedVariance < 100
    % Small tolerance so a threshold met exactly is not missed by rounding.
    reached = find(cumsum(explained(1:numericalRank)) >= options.RetainedVariance - 1e-9, 1, 'first');
    if ~isempty(reached)
        q = reached;
    end
    qRule = sprintf('smallest q with cumulative explained variance >= %g%%, capped at rank(A)', ...
        options.RetainedVariance);
else
    qRule = 'q = rank(A)';
end
model = struct();
model.reducer = 'PCA';
model.specVersion = 'v2.0';
model.mu = mu;
model.algorithm = 'svd-econ';
model.w = coeff(:, 1:q); % PCA directions remain D-by-q.
model.q = q;
model.rank = numericalRank;
model.retainedVarianceTarget = options.RetainedVariance;
model.numComponentsTarget = options.NumComponents;
model.qRule = qRule;
model.rankTolerance = rankTolerance;
model.rankRule = 'rank(A), default max(size(A))*eps(norm(A))';
model.inputDim = size(Xtrain, 2);
model.numSamples = size(Xtrain, 1);
model.latent = latent(1:q);
model.explained = explained(1:q); % percentages of total training variance
model.retainedVariancePercent = sum(model.explained);
model.fitSeconds = toc(started);
model.matlabRelease = version('-release');
model.toolbox = ver('stats');
if any(~isfinite(model.w(:))) || any(~isfinite(model.explained(:)))
    error('FaceLab:PCA:NonfiniteModel', 'PCA returned nonfinite values.');
end
end
