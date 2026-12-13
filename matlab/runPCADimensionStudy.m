function results = runPCADimensionStudy(trainMatPath, manifestPath, outputFolder)
% Five-fold PCA dimension study for Face-Learning issue #53.
% Place in repository root or matlab/, and call from repository root.
% Only aggregate metrics and a plot are written. Use the existing shared folds.
% Example: runPCADimensionStudy(trainMatPath, foldPaths.manifest, ...
%                             fullfile(privateFolder,'pca_study'))
if nargin < 3 || isempty(outputFolder)
    outputFolder = tempname;
end
if ~isfolder(outputFolder), mkdir(outputFolder); end
addpath(fullfile(pwd,'matlab'), '-begin');
assert(exist('fitPCA','file') == 2 && exist('loadFoldData','file') == 2, ...
    'Run from Face-Learning repository root.');
assert(~isempty(which('fitcnb')) && ~isempty(which('fitcnet')) && ...
    ~isempty(which('perfcurve')), 'Statistics and Machine Learning Toolbox required.');
rngBefore = rng;
restoreRng = onCleanup(@() rng(rngBefore)); %#ok<NASGU>
fixedQ = [10 20 50 100 159];
settings = ["q=10", "q=20", "q=50", "q=100", "q=159", "95%"];
rows = cell(5*numel(settings)*2,1);
idx = 0;
for fold = 1:5
    [tr,va] = loadFoldData(trainMatPath,manifestPath,fold);
    ytr = tr.y(:); yva = va.y(:);
    pca = fitPCA(tr.X,ytr);
    Ztr = transformPCA(pca,tr.X);
    Zva = transformPCA(pca,va.X);
    cumulative = cumsum(pca.explained(:));
    q95 = find(cumulative >= 95,1,'first');
    assert(~isempty(q95),'95%% variance threshold was not reached.');
    dimensions = [fixedQ q95];
    assert(all(dimensions <= pca.q),'A requested dimension exceeds numerical rank.');
    for k = 1:numel(settings)
        q = dimensions(k);
        T = Ztr(:,1:q); V = Zva(:,1:q);
        for method = ["Bayes", "MLP"]
            if method == "Bayes"
                m = fitBayes(T,ytr);
                [lab,sc,cn] = predictBayes(m,V);
            else
                m = fitMLP(T,ytr);
                [lab,sc,cn] = predictMLP(m,V);
            end
            positive = find(string(cn(:)) == "woman");
            assert(isscalar(positive),'Unexpected score column order.');
            [~,~,~,auc] = perfcurve(string(yva)=="woman",sc(:,positive),true);
            acc = mean(string(lab(:))==string(yva));
            shareMan = mean(string(lab(:))=="man");
            idx = idx+1;
            rows{idx} = table(fold,settings(k),method,q,cumulative(q),acc,auc,shareMan, ...
                'VariableNames',{'fold','setting','classifier','q','retainedVariancePercent', ...
                'accuracy','AUC','sharePredictedMan'});
        end
    end
end
results.foldMetrics = vertcat(rows{:});
results.summary = groupsummary(results.foldMetrics,{'setting','classifier'}, ...
    {'mean','std'},{'q','retainedVariancePercent','accuracy','AUC','sharePredictedMan'});
results.q95 = results.foldMetrics(results.foldMetrics.setting=="95%" & ...
    results.foldMetrics.classifier=="Bayes",{'fold','q','retainedVariancePercent'});
writetable(results.foldMetrics,fullfile(outputFolder,'pca_dimension_folds.csv'));
writetable(results.summary,fullfile(outputFolder,'pca_dimension_summary.csv'));
writetable(results.q95,fullfile(outputFolder,'pca_q95_by_fold.csv'));
fig = figure('Name','PCA dimension study','Color','w');
tiledlayout(1,2,'TileSpacing','compact');
for metric = ["AUC","accuracy"]
    nexttile; hold on; grid on;
    for method = ["Bayes","MLP"]
        means = zeros(size(settings)); deviations = means;
        for k = 1:numel(settings)
            sel = results.foldMetrics.setting==settings(k) & results.foldMetrics.classifier==method;
            values = results.foldMetrics.(char(metric)); values = values(sel);
            means(k) = mean(values); deviations(k) = std(values);
        end
        h = errorbar(fixedQ,means(1:5),deviations(1:5),'-o','LineWidth',1.4, ...
            'DisplayName',char(method));
        errorbar(mean(results.q95.q),means(6),deviations(6),'d', ...
            'Color',h.Color,'MarkerFaceColor',h.Color,'LineWidth',1.4, ...
            'LineStyle','none','DisplayName',char(method+" 95%"));
    end
    xlabel('PCA dimensions (95% marker uses mean q)'); ylabel(char(metric));
    ylim([0 1.05]); legend('Location','best');
end
exportgraphics(fig,fullfile(outputFolder,'pca_dimension_study.png'),'Resolution',200);
disp(results.q95); disp(results.summary);
fprintf('Results saved to %s\n',outputFolder);
end
