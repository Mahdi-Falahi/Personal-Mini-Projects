%% Focused analysis of the Bouc-Wen neural network parameter sweep
% MATLAB R2025a. Place beside hysteresis_identification_sweep.m.
% No retraining. Primary metric: free-run test RMSE (lower is better).
% Secondary metric: one-step test RMSE. All comparisons are descriptive.
clear; clc; close all;

%% 1. Load sweep results
sourceFolder = 'results';
outputFolder = fullfile('results_analysis');
showFigures = false;
practicalGapPct = 10; % configurable: >=10% higher mean RMSE is notable
root = fileparts(mfilename('fullpath'));
if isempty(root), root = pwd; end
src = fullfile(root,sourceFolder);
out = fullfile(root,outputFolder);
figDir = fullfile(out,'figures');
if ~isfolder(figDir), mkdir(figDir); end
visibility = 'off';
if showFigures, visibility = 'on'; end

matFile = fullfile(src,'error_matrices.mat');
if isfile(matFile)
    S = load(matFile,'Results','cfg');
    R = S.Results;
    H = sort(S.cfg.layerSizes(:));
    I = sort(S.cfg.iterationLimits(:));
    A = lower(string(S.cfg.activations(:)));
    M = lower(string(S.cfg.methods(:)));
else
    R = readtable(fullfile(src,'all_results.csv'),'TextType','string');
    % Expected grid for the full sweep (also detects missing CSV rows).
    H = [1;2;3;5;7;10]; I = [1000;2000;3000;5000];
    A = ["tanh";"relu";"sigmoid"]; M = ["euler";"ode45"];
end
required = {'Integration','Activation','HiddenNeurons','IterationLimit', ...
    'Status','RMSE_test','RMSE_free','Fit_free'};
assert(all(ismember(required,R.Properties.VariableNames)), ...
    'Results table does not match the sweep output format.');
R.Integration = lower(string(R.Integration));
R.Activation = lower(string(R.Activation));
R.Status = lower(string(R.Status));
shape = [numel(H),numel(I),numel(A),numel(M)];
[okH,h] = ismember(R.HiddenNeurons,H);
[okI,it] = ismember(R.IterationLimit,I);
[okA,a] = ismember(R.Activation,A);
[okM,m] = ismember(R.Integration,M);
assert(all(okH & okI & okA & okM),'Unknown parameter level.');
idx = sub2ind(shape,h,it,a,m);
assert(numel(unique(idx))==height(R),'Duplicate configurations found.');
valid = R.Status=="ok" & isfinite(R.RMSE_test) & R.RMSE_test>=0 ...
    & isfinite(R.RMSE_free) & R.RMSE_free>=0;
One = nan(shape); Free = nan(shape);
One(idx(valid)) = R.RMSE_test(valid);
Free(idx(valid)) = R.RMSE_free(valid);
assert(any(valid),'No valid configurations found.');
fprintf('Usable runs: %d / %d expected.\n',nnz(valid),prod(shape));
if nnz(valid) < prod(shape)
    warning('Missing/failed runs are excluded; comparisons use complete matched blocks.');
end

%% 2. Numerical comparison of integration and activation (no extra plots)
% Use only (H,I) settings for which ALL solver/activation combinations
% succeeded. This gives both factors the same balanced comparison grid.
F = reshape(Free,shape(1)*shape(2),shape(3),shape(4));
P = reshape(One,shape(1)*shape(2),shape(3),shape(4));
complete = all(reshape(isfinite(F),size(F,1),[]),2) ...
         & all(reshape(isfinite(P),size(P,1),[]),2);
assert(any(complete),['No (H,I) setting has all solver/activation runs. ' ...
    'A balanced average comparison cannot be made.']);
F = F(complete,:,:); P = P(complete,:,:);
% Each row matches the other parameters exactly. Columns are factor levels.
solverF = reshape(F,[],numel(M));
solverP = reshape(P,[],numel(M));
actF = reshape(permute(F,[1 3 2]),[],numel(A));
actP = reshape(permute(P,[1 3 2]),[],numel(A));
[SolverSummary,bestM] = compareLevels("Integration",M,solverP,solverF,practicalGapPct);
[ActivationSummary,bestA] = compareLevels("Activation",A,actP,actF,practicalGapPct);
Comparison = [SolverSummary; ActivationSummary];
selectedSolver = M(bestM); selectedActivation = A(bestA);
% Check whether the best marginal levels also form the best joint pair.
JointMeanFree = reshape(mean(F,1),numel(A),numel(M));
[bestJointMean,jointIdx] = min(JointMeanFree(:));
[jointA,jointM] = ind2sub(size(JointMeanFree),jointIdx);
selectedJointMean = JointMeanFree(bestA,bestM);
fprintf('\nAverage comparison (%d complete H/I settings):\n',nnz(complete));
disp(Comparison);
fprintf('Selected by marginal mean free-run RMSE: %s / %s\n', ...
    char(selectedSolver),char(selectedActivation));

%% 3. Main analysis: effect of hidden neurons and iteration limit
% Marginal arithmetic means, keeping all other settings balanced.
% Show the overall sweep and the chosen solver/activation separately.
SelectedOne = One(:,:,bestA,bestM);
SelectedFree = Free(:,:,bestA,bestM);
assert(any(isfinite(SelectedFree(:))),'No valid runs in selected combination.');
LayerEffect = factorEffect('HiddenNeurons',H,1,One,Free,SelectedOne,SelectedFree);
IterationEffect = factorEffect('IterationLimit',I,2,One,Free,SelectedOne,SelectedFree);
fprintf('\nHidden layer size effect:\n'); disp(LayerEffect);
fprintf('\nIteration limit effect:\n'); disp(IterationEffect);

% Actual best observed model in the chosen pair, and in the full sweep.
% Tie breaking: fewer neurons, smaller iteration budget, then one-step RMSE.
cols = {'Integration','Activation','HiddenNeurons','IterationLimit', ...
    'RMSE_test','RMSE_free','Fit_free'};
Q = sortrows(R(valid,cols),{'RMSE_free','HiddenNeurons','IterationLimit','RMSE_test'});
BestOverall = Q(1,:);
Q = Q(Q.Integration==selectedSolver & Q.Activation==selectedActivation,:);
BestSelected = Q(1,:);
fprintf('\nBest model for selected combination:\n'); disp(BestSelected);
fprintf('Best model in full sweep:\n'); disp(BestOverall);

%% 4. Only three figures
plotEffect(LayerEffect,H,'Hidden neurons','Effect of hidden layer size', ...
    fullfile(figDir,'layer_size_effect.png'),visibility);
plotEffect(IterationEffect,I,'Iteration limit','Effect of iteration limit', ...
    fullfile(figDir,'iteration_limit_effect.png'),visibility);
fig = figure('Color','w','Visible',visibility,'Position',[100 100 1180 520]);
tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');
heatPanel(nexttile,SelectedOne,H,I,'One-step test RMSE');
heatPanel(nexttile,SelectedFree,H,I,'Free-run test RMSE');
sgtitle(fig,sprintf('Selected combination: %s / %s', ...
    char(selectedSolver),char(selectedActivation)),'Interpreter','none');
exportgraphics(fig,fullfile(figDir,'selected_error_heatmaps.png'),'Resolution',250);
if ~showFigures, close(fig); end

%% 5. Compact numerical outputs
writetable(Comparison,fullfile(out,'solver_activation_comparison.csv'));
writetable(LayerEffect,fullfile(out,'layer_size_effect.csv'));
writetable(IterationEffect,fullfile(out,'iteration_limit_effect.csv'));
rowNames = cellstr(compose('H%d',H));
colNames = cellstr(compose('I%d',I'));
T = array2table(SelectedOne,'RowNames',rowNames,'VariableNames',colNames);
writetable(T,fullfile(out,'selected_one_step_rmse.csv'),'WriteRowNames',true);
T = array2table(SelectedFree,'RowNames',rowNames,'VariableNames',colNames);
writetable(T,fullfile(out,'selected_free_run_rmse.csv'),'WriteRowNames',true);
save(fullfile(out,'focused_analysis.mat'),'Comparison','LayerEffect','IterationEffect', ...
    'SelectedOne','SelectedFree','H','I','A','M','selectedSolver','selectedActivation', ...
    'BestSelected','BestOverall','JointMeanFree','complete','practicalGapPct');

%% 6. Short automatically generated Markdown summary for GitHub
fid = fopen(fullfile(out,'summary.md'),'w');
assert(fid~=-1,'Could not create summary.md.');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'# Focused parameter comparison\n\n');
fprintf(fid,'Usable configurations: %d/%d. Complete size/iteration settings for solver and activation comparison: %d/%d.\n\n', ...
    nnz(valid),prod(shape),nnz(complete),numel(complete));
fprintf(fid,['Primary metric: free-run test RMSE. All averages are arithmetic means over matched settings; ' ...
    'lower RMSE is better. One-step test RMSE is secondary.\n\n']);
fprintf(fid,'## Solver and activation averages\n\n');
fprintf(fid,'| Factor | Level | Matched settings | Mean one-step RMSE | Mean free-run RMSE | Gap vs best (%%) | Wins vs best (%%) | Assessment |\n');
fprintf(fid,'|---|---|---:|---:|---:|---:|---:|---|\n');
for j=1:height(Comparison)
    fprintf(fid,'| %s | %s | %d | %.6g | %.6g | %.2f | %s | %s |\n', ...
        char(Comparison.Factor(j)),char(Comparison.Level(j)),Comparison.MatchedSettings(j), ...
        Comparison.MeanOneStepRMSE(j),Comparison.MeanFreeRunRMSE(j), ...
        Comparison.GapVsBestPct(j),formatPct(Comparison.WinVsBestPct(j)), ...
        char(Comparison.Assessment(j)));
end
fprintf(fid,['\nGap = percentage by which a level''s mean free-run RMSE exceeds its factor winner. ' ...
    'Wins = fraction of matched settings where that level has strictly lower free-run RMSE than the winner. ' ...
    'A gap of %.1f%% or more is marked as practically notable (user-configurable, not a significance test).\n\n'],practicalGapPct);
fprintf(fid,'Selected marginal winners: **%s / %s**, joint mean free-run RMSE %.6g.\n\n', ...
    char(selectedSolver),char(selectedActivation),selectedJointMean);
fprintf(fid,'Best joint average: %s / %s, mean free-run RMSE %.6g.\n\n', ...
    char(M(jointM)),char(A(jointA)),bestJointMean);
if bestJointMean < selectedJointMean
    fprintf(fid,'The independent marginal winners do not minimize the joint mean; the heatmaps intentionally use the marginal winners.\n\n');
end
fprintf(fid,'## Hidden neurons and iteration limit\n\n');
writeEffect(fid,LayerEffect,'HiddenNeurons','Hidden neurons','layer_size_effect.png');
writeEffect(fid,IterationEffect,'IterationLimit','Iteration limit','iteration_limit_effect.png');
fprintf(fid,'## Selected combination: error matrices\n\n');
fprintf(fid,'![Selected error matrices](figures/selected_error_heatmaps.png)\n\n');
writeBest(fid,'Best observed model in the selected combination',BestSelected);
writeBest(fid,'Best observed model in the full sweep',BestOverall);
fprintf(fid,['## Interpretation limits\n\n' ...
    'Results use one random seed and one held-out input trajectory, reused for ranking. ' ...
    'They do not establish statistical significance, uncertainty across independent experiments, or independent final-test performance. ' ...
    'Matched win rates and relative gaps describe this grid only. Solver-specific target outputs differ, ' ...
    'so lower identification RMSE does not demonstrate greater numerical or physical accuracy. ' ...
    'Iteration limits are maximum budgets, not necessarily actual optimizer iterations. ' ...
    'NaN cells represent unavailable/failed runs; incomplete matched blocks are omitted from averages.\n']);
clear cleanup; % closes summary file now
fprintf('\nFocused analysis saved to:\n%s\n',out);

%% Local functions
function [T,best] = compareLevels(factor,levels,P,F,threshold)
    avgP = mean(P,1)'; avgF = mean(F,1)';
    [minimum,best] = min(avgF);
    gap = nan(size(avgF));
    if minimum>0
        gap = 100*(avgF/minimum-1);
    else
        gap(avgF==0)=0; gap(avgF>0)=Inf;
    end
    wins = nan(size(avgF)); assessment = strings(size(avgF));
    for k=1:numel(levels)
        if k==best
            assessment(k)="Best mean";
        else
            wins(k)=100*mean(F(:,k)<F(:,best));
            if gap(k)>=threshold, assessment(k)="Notable mean gap";
            else, assessment(k)="Small mean gap"; end
        end
    end
    T=table(repmat(factor,numel(levels),1),levels(:), ...
        repmat(size(F,1),numel(levels),1),avgP,avgF,gap,wins,assessment, ...
        'VariableNames',{'Factor','Level','MatchedSettings','MeanOneStepRMSE', ...
        'MeanFreeRunRMSE','GapVsBestPct','WinVsBestPct','Assessment'});
end

function T = factorEffect(name,levels,d,One,Free,SelOne,SelFree)
    [a,b,n] = matchedMeans(One,Free,d,numel(levels));
    [c,e,ns] = matchedMeans(SelOne,SelFree,d,numel(levels));
    T=table(levels(:),a,b,c,e,repmat(n,numel(levels),1), ...
        repmat(ns,numel(levels),1),'VariableNames',{name, ...
        'OverallOneStepRMSE','OverallFreeRunRMSE','SelectedOneStepRMSE', ...
        'SelectedFreeRunRMSE','OverallMatchedBlocks','SelectedMatchedBlocks'});
end

function [a,b,n] = matchedMeans(P,F,d,k)
    order=[setdiff(1:ndims(F),d,'stable'),d];
    P=reshape(permute(P,order),[],k);
    F=reshape(permute(F,order),[],k);
    ok=all(isfinite(P)&isfinite(F),2); n=nnz(ok);
    if n==0
        a=nan(k,1); b=a;
    else
        a=mean(P(ok,:),1)'; b=mean(F(ok,:),1)';
    end
end

function plotEffect(T,x,xLabel,mainTitle,file,visibility)
    f=figure('Color','w','Visible',visibility,'Position',[100 100 1000 420]);
    tiledlayout(f,1,2,'TileSpacing','compact','Padding','compact');
    names={'OneStep','FreeRun'}; titles={'One-step prediction','Free-run simulation'};
    for j=1:2
        ax=nexttile; hold(ax,'on');
        y1=T.(['Overall' names{j} 'RMSE']);
        y2=T.(['Selected' names{j} 'RMSE']);
        plot(ax,x,y1,'o-','LineWidth',1.6,'MarkerSize',6);
        plot(ax,x,y2,'s--','LineWidth',1.6,'MarkerSize',6);
        vals=[y1;y2]; vals=vals(isfinite(vals));
        if ~isempty(vals) && all(vals>0), set(ax,'YScale','log'); end
        grid(ax,'on'); xticks(ax,x); xlabel(ax,xLabel); ylabel(ax,'Mean test RMSE');
        title(ax,titles{j}); legend(ax,{'All solver/activation pairs','Selected pair'},'Location','best');
    end
    sgtitle(f,mainTitle);
    exportgraphics(f,file,'Resolution',250);
    if strcmp(visibility,'off'), close(f); end
end

function heatPanel(ax,D,H,I,ttl)
    % Color shows log10 RMSE; text shows actual RMSE, not the logarithm.
    positive=D(isfinite(D)&D>0);
    if isempty(positive), floorValue=1e-12; else, floorValue=max(realmin,min(positive)/10); end
    C=log10(max(D,floorValue)); C(~isfinite(D))=NaN;
    img=imagesc(ax,C); img.AlphaData=isfinite(D);
    ax.Color=[.85 .85 .85]; colormap(ax,parula(256));
    finiteC=C(isfinite(C));
    if isempty(finiteC), lo=-1; hi=1;
    else, lo=min(finiteC); hi=max(finiteC); if lo==hi, lo=lo-.5; hi=hi+.5; end; end
    clim(ax,[lo hi]); cb=colorbar(ax); cb.Label.String='log_{10}(RMSE)';
    ax.YDir='normal'; xticks(ax,1:numel(I)); xticklabels(ax,string(I));
    yticks(ax,1:numel(H)); yticklabels(ax,string(H));
    xlabel(ax,'Iteration limit'); ylabel(ax,'Hidden neurons'); title(ax,ttl);
    good=find(isfinite(D)); [~,j]=min(D(good));
    for r=1:numel(H)
        for c=1:numel(I)
            if ~isfinite(D(r,c)), label='N/A'; color='k';
            else
                label=sprintf('%.3g',D(r,c)); color='k';
                if C(r,c)<lo+.48*(hi-lo), color='w'; end
            end
            text(ax,c,r,label,'HorizontalAlignment','center','Color',color,'FontSize',10);
        end
    end
    if ~isempty(good)
        [r,c]=ind2sub(size(D),good(j));
        rectangle(ax,'Position',[c-.48 r-.48 .96 .96],'EdgeColor','r','LineWidth',2);
    end
end

function s=formatPct(x)
    if isnan(x), s='-'; else, s=sprintf('%.1f',x); end
end

function writeEffect(fid,T,name,label,figureName)
    fprintf(fid,'### %s\n\n',label);
    fprintf(fid,'| %s | Overall one-step | Overall free-run | Selected one-step | Selected free-run | Overall matched blocks | Selected matched blocks |\n',label);
    fprintf(fid,'|---:|---:|---:|---:|---:|---:|---:|\n');
    for j=1:height(T)
        fprintf(fid,'| %d | %.6g | %.6g | %.6g | %.6g | %d | %d |\n', ...
            T.(name)(j),T.OverallOneStepRMSE(j),T.OverallFreeRunRMSE(j), ...
            T.SelectedOneStepRMSE(j),T.SelectedFreeRunRMSE(j), ...
            T.OverallMatchedBlocks(j),T.SelectedMatchedBlocks(j));
    end
    % Quantify change from smallest to largest level, without assuming monotonicity.
    for field={'OverallFreeRunRMSE','SelectedFreeRunRMSE'}
        v=T.(field{1});
        if all(isfinite(v)) && v(1)>0
            [mn,j]=min(v);
            fprintf(fid,'\n%s: level %d to %d changes mean RMSE by %+.2f%%; lowest mean is %.6g at level %d.\n', ...
                field{1},T.(name)(1),T.(name)(end),100*(v(end)/v(1)-1),mn,T.(name)(j));
        end
    end
    fprintf(fid,'\n![%s effect](figures/%s)\n\n',label,figureName);
end

function writeBest(fid,label,T)
    fprintf(fid,'**%s:** %s / %s, %d neurons, iteration limit %d; one-step RMSE %.6g, free-run RMSE %.6g, free-run fit %.2f%%.\n\n', ...
        label,char(T.Integration),char(T.Activation),T.HiddenNeurons,T.IterationLimit, ...
        T.RMSE_test,T.RMSE_free,T.Fit_free);
end
