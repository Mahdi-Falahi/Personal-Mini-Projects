%% Neural network system identification of Bouc-Wen hysteresis
% Full factorial comparison of numerical integration and NARX settings.
% MATLAB R2025a; requires Statistics and Machine Learning Toolbox.
% Run this script from the MATLAB Editor. Local functions are at the end.
clear; clc; close all;

%% 1. Configuration
quickRun = false;           % true: small smoke test; false: all 144 models
resumeSweep = true;         % reuse matching checkpoint (false starts over)
showFigures = false;        % PNGs are saved regardless of this setting
saveMATLABFigures = false;  % also save editable .fig files if desired

cfg.Ts = 0.02;
cfg.seed = 42;
cfg.methods = ["euler", "ode45"];
cfg.layerSizes = [1 2 3 5 7 10];
cfg.iterationLimits = [1000 2000 3000 5000];
cfg.activations = ["tanh", "relu", "sigmoid"];
cfg.reference = [10 3000];   % [hidden neurons, iteration limit], tanh
cfg.trainDuration = 100;
cfg.testDuration = 30;
cfg.odeRelTol = 1e-8;
cfg.odeAbsTol = 1e-10;
cfg.p = struct('A',1,'beta',0.5,'gamma',0.5,'n',2,'k',0.3,'alpha',1);
if quickRun
    cfg.layerSizes = 3;
    cfg.iterationLimits = 1000;
    cfg.reference = [3 1000];
end
rng(cfg.seed,'twister');

root = fileparts(mfilename('fullpath'));
if isempty(root), root = pwd; end
if quickRun, folder = 'results_quick'; else, folder = 'results'; end
outDir = fullfile(root,folder);
figDir = fullfile(outDir,'figures');
matDir = fullfile(outDir,'matrices');
if ~isfolder(figDir), mkdir(figDir); end
if ~isfolder(matDir), mkdir(matDir); end
checkpoint = fullfile(outDir,'checkpoint.mat');
if showFigures, visibility = 'on'; else, visibility = 'off'; end

% Dimensions: [hidden neurons, iteration limit, activation, solver].
shape = [numel(cfg.layerSizes), numel(cfg.iterationLimits), ...
         numel(cfg.activations), numel(cfg.methods)];
metricNames = {'RMSE_train','RMSE_test','RMSE_free','Fit_test','Fit_free', ...
    'RMSE_naive','RMSE_improvement','Error_ratio','Actual_iterations','Training_seconds'};
for j = 1:numel(metricNames)
    metrics.(metricNames{j}) = nan(shape);
end
completed = false(shape);
status = repmat("pending",shape);
message = strings(shape);
reference = cell(1,numel(cfg.methods));
if resumeSweep && isfile(checkpoint)
    old = load(checkpoint);
    if isequaln(old.cfg,cfg)
        metrics = old.metrics;
        completed = old.completed;
        status = old.status;
        message = old.message;
        reference = old.reference;
        fprintf('Resuming: %d of %d experiments already attempted.\n', ...
            nnz(completed),numel(completed));
    else
        fprintf('Checkpoint settings differ; starting a new sweep.\n');
    end
end

%% 2. Generate inputs (identical for both integration methods)
Ts = cfg.Ts;
t_demo = (0:Ts:100)';
u_demo = 2*sin(2*pi*0.2*t_demo);
t_train = (0:Ts:cfg.trainDuration)';
u_train = 1.2*sin(2*pi*0.13*t_train) ...
        + 0.6*sin(2*pi*0.37*t_train) ...
        + 0.3*sin(2*pi*0.71*t_train);
t_test = (0:Ts:cfg.testDuration)';
amp = 0.5 + 1.5*t_test/t_test(end);
u_test = amp.*sin(2*pi*0.2*t_test);

% Generate each dataset once per solver, including the demonstration loop.
data = struct([]);
for m = 1:numel(cfg.methods)
    method = cfg.methods(m);
    fprintf('Generating datasets using %s...\n',char(method));
    [data(m).y_demo,data(m).z_demo] = simulateBoucWen(u_demo,Ts,method,cfg);
    data(m).y_train = simulateBoucWen(u_train,Ts,method,cfg);
    data(m).y_test = simulateBoucWen(u_test,Ts,method,cfg);
    saveDatasetFigures(data(m),t_demo,u_demo,t_train,u_train,t_test,u_test, ...
        method,figDir,visibility,saveMATLABFigures);
end

% Compare the numerical solvers directly on the same input trajectories.
integrationComparison = table(["demo";"train";"test"],nan(3,1),nan(3,1), ...
    'VariableNames',{'Dataset','RMSE_Euler_vs_ODE45','MaxAbsDifference'});
fields = {'y_demo','y_train','y_test'};
for j = 1:3
    delta = data(1).(fields{j}) - data(2).(fields{j});
    integrationComparison.RMSE_Euler_vs_ODE45(j) = sqrt(mean(delta.^2));
    integrationComparison.MaxAbsDifference(j) = max(abs(delta));
end
writetable(integrationComparison,fullfile(outDir,'integration_comparison.csv'));
f = newFigure(visibility,[100 100 1050 720]);
tiledlayout(f,2,2,'TileSpacing','compact','Padding','compact');
nexttile; plot(t_demo,u_demo); grid on; xlabel('Time (s)'); ylabel('Input');
title('Sinusoidal input'); xlim([0 20]);
nexttile; plot(t_demo,data(1).y_demo,'b',t_demo,data(2).y_demo,'r--');
grid on; xlabel('Time (s)'); ylabel('Output'); title('Solver comparison');
legend('Euler','ODE45','Location','best'); xlim([0 20]);
nexttile; plot(u_demo,data(1).y_demo,'b',u_demo,data(2).y_demo,'r--');
grid on; xlabel('Input'); ylabel('Output'); title('Hysteresis loops');
legend('Euler','ODE45','Location','best');
nexttile; plot(t_demo,data(1).y_demo-data(2).y_demo); grid on;
xlabel('Time (s)'); ylabel('Euler - ODE45'); title('Integration difference');
sgtitle(f,'Bouc-Wen numerical integration comparison');
writeFigure(f,figDir,'integration_comparison',saveMATLABFigures);

%% 3. Full factorial training and evaluation
% Each model is trained and tested on data generated by the SAME solver.
% Test data are not used in fitrnet. The sweep is exploratory, not an
% independent assessment of a test-selected hyperparameter configuration.
for m = 1:numel(cfg.methods)
    method = cfg.methods(m);
    y_train = data(m).y_train;
    y_test = data(m).y_test;
    X_train = makeRegressors(u_train,y_train);
    Y_train = y_train(2:end);
    X_test = makeRegressors(u_test,y_test);
    Y_test = y_test(2:end);
    denom = norm(Y_test-mean(Y_test));
    naive = sqrt(mean((Y_test-y_test(1:end-1)).^2));

    for a = 1:numel(cfg.activations)
        activation = cfg.activations(a);
        for h = 1:numel(cfg.layerSizes)
            neurons = cfg.layerSizes(h);
            for it = 1:numel(cfg.iterationLimits)
                limit = cfg.iterationLimits(it);
                idx = {h,it,a,m};
                if completed(idx{:}), continue; end
                fprintf('\n[%d/%d] %s | %s | H=%d | limit=%d\n', ...
                    nnz(completed)+1,numel(completed),char(method), ...
                    char(activation),neurons,limit);
                try
                    % Independent fits with a fixed seed, not warm starts.
                    rng(cfg.seed,'twister');
                    timer = tic;
                    net = fitrnet(X_train,Y_train, ...
                        'LayerSizes',neurons,'Activations',char(activation), ...
                        'Standardize',true,'Lambda',0,'IterationLimit',limit);
                    metrics.Training_seconds(idx{:}) = toc(timer);
                    metrics.Actual_iterations(idx{:}) = net.ConvergenceInfo.Iterations;

                    % One-step predictions: use the measured previous output.
                    Y_train_pred = predict(net,X_train);
                    Y_test_pred = predict(net,X_test);
                    if any(~isfinite(Y_train_pred)) || any(~isfinite(Y_test_pred))
                        error('Nonfinite one-step predictions.');
                    end
                    e_train = Y_train-Y_train_pred;
                    e_test = Y_test-Y_test_pred;
                    metrics.RMSE_train(idx{:}) = sqrt(mean(e_train.^2));
                    metrics.RMSE_test(idx{:}) = sqrt(mean(e_test.^2));
                    metrics.Fit_test(idx{:}) = 100*(1-norm(e_test)/denom);
                    metrics.RMSE_naive(idx{:}) = naive;
                    metrics.RMSE_improvement(idx{:}) = ...
                        100*(1-metrics.RMSE_test(idx{:})/naive);

                    % Free-run: initialize once; then feed predictions back.
                    y_free = simulateNetwork(net,u_test,y_test(1),activation, ...
                        X_test,Y_test_pred);
                    e_free = Y_test-y_free(2:end);
                    if all(isfinite(e_free))
                        metrics.RMSE_free(idx{:}) = sqrt(mean(e_free.^2));
                        metrics.Fit_free(idx{:}) = 100*(1-norm(e_free)/denom);
                        status(idx{:}) = "ok";
                    else
                        metrics.RMSE_free(idx{:}) = Inf;
                        metrics.Fit_free(idx{:}) = -Inf;
                        status(idx{:}) = "nonfinite rollout";
                    end
                    metrics.Error_ratio(idx{:}) = ...
                        metrics.RMSE_free(idx{:})/metrics.RMSE_test(idx{:});
                    fprintf('  Train RMSE %.6g | Test RMSE %.6g | Free RMSE %.6g | Fit %.2f%%\n', ...
                        metrics.RMSE_train(idx{:}),metrics.RMSE_test(idx{:}), ...
                        metrics.RMSE_free(idx{:}),metrics.Fit_free(idx{:}));

                    % Save predictions for a fixed representative model, not
                    % one chosen by the smallest test error.
                    if activation == "tanh" && neurons == cfg.reference(1) ...
                            && limit == cfg.reference(2)
                        reference{m} = struct('trainPred',Y_train_pred, ...
                            'testPred',Y_test_pred,'freePred',y_free);
                        % Save compact trained model for reuse in MATLAB.
                        referenceNet = compact(net); %#ok<NASGU>
                        save(fullfile(outDir,sprintf('reference_model_%s.mat',char(method))), ...
                            'referenceNet','cfg');
                    end
                catch ME
                    status(idx{:}) = "failed";
                    message(idx{:}) = string(ME.message);
                    fprintf(2,'  FAILED: %s\n',ME.message);
                end
                completed(idx{:}) = true;
                % Checkpoint after every attempted experiment. An interrupted
                % experiment can be repeated on the next run of this script.
                tmp = fullfile(outDir,'checkpoint_tmp.mat');
                save(tmp,'cfg','metrics','completed','status','message','reference');
                movefile(tmp,checkpoint,'f');
            end
        end
    end
end

%% 4. Export error matrices and full comparison table
% Rows = hidden neurons, columns = iteration limits, pages = activations,
% fourth dimension = integration methods. NaN = unavailable/failed metric.
[H,I,A,M] = ndgrid(1:shape(1),1:shape(2),1:shape(3),1:shape(4));
methodCol = cfg.methods(M(:)); methodCol = methodCol(:);
activationCol = cfg.activations(A(:)); activationCol = activationCol(:);
neuronsCol = cfg.layerSizes(H(:)); neuronsCol = neuronsCol(:);
limitCol = cfg.iterationLimits(I(:)); limitCol = limitCol(:);
Results = table(methodCol,activationCol,neuronsCol,limitCol, ...
    5*neuronsCol+1,status(:),message(:), ...
    'VariableNames',{'Integration','Activation','HiddenNeurons', ...
    'IterationLimit','TrainableParameters','Status','Message'});
for j = 1:numel(metricNames)
    name = metricNames{j};
    values = metrics.(name);
    Results.(name) = values(:);
end
writetable(Results,fullfile(outDir,'all_results.csv'));

% Also expose the named numeric arrays in the workspace and MAT file.
RMSE_train = metrics.RMSE_train;
RMSE_test = metrics.RMSE_test;
RMSE_free = metrics.RMSE_free;
Fit_test = metrics.Fit_test;
Fit_free = metrics.Fit_free;
RMSE_naive = metrics.RMSE_naive;
RMSE_improvement = metrics.RMSE_improvement;
Error_ratio = metrics.Error_ratio;
Actual_iterations = metrics.Actual_iterations;
Training_seconds = metrics.Training_seconds;
layerSizes = cfg.layerSizes;
iterationLimits = cfg.iterationLimits;
activations = cfg.activations;
integrationMethods = cfg.methods;

% A human-readable CSV matrix for each metric / activation / solver.
rowNames = cellstr(compose('H%d',layerSizes(:)));
columnNames = cellstr(compose('I%d',iterationLimits(:)'));
for m = 1:shape(4)
    for a = 1:shape(3)
        for j = 1:numel(metricNames)
            name = metricNames{j};
            values = metrics.(name);
            T = array2table(values(:,:,a,m),'RowNames',rowNames, ...
                'VariableNames',columnNames);
            T.Properties.DimensionNames{1} = 'HiddenNeurons';
            filename = sprintf('%s_%s_%s.csv',name, ...
                char(integrationMethods(m)),char(activations(a)));
            writetable(T,fullfile(matDir,filename),'WriteRowNames',true);
        end
    end
end
save(fullfile(outDir,'error_matrices.mat'),'-struct','metrics');
save(fullfile(outDir,'error_matrices.mat'),'cfg','layerSizes','iterationLimits', ...
    'activations','integrationMethods','Results','integrationComparison','-append');

% Exploratory ranking; no claim of independent final test performance.
valid = Results.Status == "ok" & isfinite(Results.RMSE_free);
RankedResults = sortrows(Results(valid,:),'RMSE_free','ascend');
writetable(RankedResults,fullfile(outDir,'ranked_by_free_run_rmse.csv'));
fprintf('\nTop successful configurations on the exploratory test trajectory:\n');
cols = {'Integration','Activation','HiddenNeurons','IterationLimit', ...
    'RMSE_train','RMSE_test','RMSE_free','Fit_free','Actual_iterations'};
disp(RankedResults(1:min(10,height(RankedResults)),cols));
fprintf('Attempted: %d | Successful: %d | Other: %d\n', ...
    nnz(completed),nnz(valid),nnz(completed)-nnz(valid));

%% 5. Export README-ready performance plots and comparison heatmaps
for m = 1:shape(4)
    if ~isempty(reference{m})
        saveReferenceFigures(reference{m},data(m),t_train,t_test,u_test, ...
            cfg.methods(m),cfg.reference,figDir,visibility,saveMATLABFigures);
    end
end
heatmapMetrics = {'RMSE_train','RMSE_test','RMSE_free','Fit_test','Fit_free'};
for j = 1:numel(heatmapMetrics)
    name = heatmapMetrics{j};
    saveComparisonHeatmap(metrics.(name),name,cfg,figDir,visibility,saveMATLABFigures);
end
fprintf('\nResults saved in:\n%s\n',outDir);

%% Local functions
function [y,z] = simulateBoucWen(u,Ts,method,cfg)
    % Assume linear input interpolation between consecutive samples.
    % Both solvers see the SAME constant velocity on each interval.
    % Integrating ode45 separately per interval avoids crossing slope jumps.
    u = u(:);
    p = cfg.p;
    z = zeros(size(u));
    du = diff(u)/Ts;
    options = odeset('RelTol',cfg.odeRelTol,'AbsTol',cfg.odeAbsTol, ...
        'MaxStep',Ts);
    for i = 1:numel(u)-1
        v = du(i);
        rhs = @(state) p.A*v - p.beta*abs(v)*abs(state).^(p.n-1).*state ...
            - p.gamma*v*abs(state).^p.n;
        switch method
            case "euler"
                z(i+1) = z(i)+Ts*rhs(z(i));
            case "ode45"
                if v == 0
                    z(i+1) = z(i);
                else
                    [~,zInterval] = ode45(@(~,state) rhs(state),[0 Ts],z(i),options);
                    z(i+1) = zInterval(end);
                end
            otherwise
                error('Unknown integration method: %s',char(method));
        end
    end
    y = p.k*u+p.alpha*z;
end

function X = makeRegressors(u,y)
    X = [u(2:end),u(1:end-1),y(1:end-1)];
end

function y = simulateNetwork(net,u,y0,activation,Xcheck,Ycheck)
    % Cache weights and standardization for fast scalar recursive inference.
    % Check the implementation against MATLAB predict before using it.
    W1 = net.LayerWeights{1}; W2 = net.LayerWeights{2};
    b1 = net.LayerBiases{1}(:); b2 = net.LayerBiases{2};
    mu = net.Mu(:)'; sigma = net.Sigma(:)';
    if isempty(mu), mu = zeros(1,3); sigma = ones(1,3); end
    forward = @(x) forwardNetwork(x,W1,b1,W2,b2,mu,sigma,activation);
    try
        check = forward(Xcheck);
        assert(isequal(size(check),size(Ycheck)) && all(isfinite(check)) && ...
            max(abs(check-Ycheck)) <= 1e-9*(1+max(abs(Ycheck))), ...
            'Fast inference differs from predict.');
    catch
        warning('Fast inference check failed; using MATLAB predict.');
        forward = @(x) predict(net,x);
    end
    y = nan(size(u)); y(1) = y0;
    for i = 2:numel(u)
        y(i) = forward([u(i),u(i-1),y(i-1)]);
        if ~isfinite(y(i)), break; end
    end
end

function y = forwardNetwork(X,W1,b1,W2,b2,mu,sigma,activation)
    H = ((X-mu)./sigma)*W1' + b1';
    switch activation
        case "tanh",    H = tanh(H);
        case "relu",    H = max(H,0);
        case "sigmoid", H = 1./(1+exp(-H));
        otherwise, error('Unknown activation.');
    end
    y = H*W2' + b2;
end

function f = newFigure(visibility,position)
    f = figure('Color','w','Visible',visibility,'Position',position);
end

function writeFigure(f,folder,stem,saveFig)
    exportgraphics(f,fullfile(folder,[stem '.png']),'Resolution',200);
    if saveFig, savefig(f,fullfile(folder,[stem '.fig'])); end
    if strcmp(f.Visible,'off'), close(f); end
end

function saveDatasetFigures(d,t,u,tt,ut,te,ue,method,folder,visibility,saveFig)
    name = char(method);
    f = newFigure(visibility,[100 100 1050 720]);
    tiledlayout(f,2,2,'TileSpacing','compact','Padding','compact');
    nexttile; plot(t,u); grid on; xlabel('Time (s)'); ylabel('Input');
    title('System input'); xlim([0 20]);
    nexttile; plot(t,d.y_demo); grid on; xlabel('Time (s)'); ylabel('Output');
    title('System output'); xlim([0 20]);
    nexttile; plot(t,d.z_demo); grid on; xlabel('Time (s)'); ylabel('State z');
    title('Internal hysteretic state'); xlim([0 20]);
    nexttile; plot(u,d.y_demo,'LineWidth',1.2); grid on;
    xlabel('Input'); ylabel('Output'); title('Hysteresis loop');
    sgtitle(f,['Bouc-Wen model | ' name]);
    writeFigure(f,folder,['system_' name],saveFig);

    f = newFigure(visibility,[100 100 1050 720]);
    tiledlayout(f,2,2,'TileSpacing','compact','Padding','compact');
    nexttile; plot(tt,ut,tt,d.y_train); grid on; xlabel('Time (s)');
    ylabel('Signal'); title('Training data'); legend('Input','Output');
    nexttile; plot(ut,d.y_train); grid on; xlabel('Input'); ylabel('Output');
    title('Training hysteresis');
    nexttile; plot(te,ue,te,d.y_test); grid on; xlabel('Time (s)');
    ylabel('Signal'); title('Testing data'); legend('Input','Output');
    nexttile; plot(ue,d.y_test); grid on; xlabel('Input'); ylabel('Output');
    title('Testing hysteresis');
    sgtitle(f,['Training and testing data | ' name]);
    writeFigure(f,folder,['datasets_' name],saveFig);
end

function saveReferenceFigures(r,d,tt,te,ue,method,ref,folder,visibility,saveFig)
    name = char(method);
    label = sprintf('%s | tanh | H=%d | limit=%d',name,ref(1),ref(2));
    f = newFigure(visibility,[100 100 1050 620]);
    tiledlayout(f,2,1,'TileSpacing','compact','Padding','compact');
    nexttile; plot(tt(2:end),d.y_train(2:end),'b',tt(2:end),r.trainPred,'r--');
    grid on; xlabel('Time (s)'); ylabel('Output'); legend('Actual','Predicted');
    title('Training prediction'); xlim([0 20]);
    nexttile; plot(tt(2:end),d.y_train(2:end)-r.trainPred); grid on;
    xlabel('Time (s)'); ylabel('Error'); title('Training error');
    sgtitle(f,label); writeFigure(f,folder,['training_' name],saveFig);

    f = newFigure(visibility,[100 100 1050 820]);
    tiledlayout(f,3,1,'TileSpacing','compact','Padding','compact');
    nexttile; plot(te(2:end),d.y_test(2:end),'b',te(2:end),r.testPred,'r--');
    grid on; xlabel('Time (s)'); ylabel('Output'); legend('Actual','Predicted');
    title('One-step prediction');
    nexttile; plot(te(2:end),d.y_test(2:end)-r.testPred); grid on;
    xlabel('Time (s)'); ylabel('Error'); title('One-step prediction error');
    nexttile; plot(ue(2:end),d.y_test(2:end),'b',ue(2:end),r.testPred,'r--');
    grid on; xlabel('Input'); ylabel('Output'); legend('Actual','Predicted');
    title('One-step hysteresis reconstruction');
    sgtitle(f,label); writeFigure(f,folder,['one_step_' name],saveFig);

    f = newFigure(visibility,[100 100 1050 820]);
    tiledlayout(f,3,1,'TileSpacing','compact','Padding','compact');
    nexttile; plot(te,d.y_test,'b',te,r.freePred,'r--'); grid on;
    xlabel('Time (s)'); ylabel('Output'); legend('Actual','Free-run');
    title('Free-run simulation');
    nexttile; plot(te(2:end),d.y_test(2:end)-r.freePred(2:end)); grid on;
    xlabel('Time (s)'); ylabel('Error'); title('Free-run simulation error');
    nexttile; plot(ue,d.y_test,'b',ue,r.freePred,'r--'); grid on;
    xlabel('Input'); ylabel('Output'); legend('Actual','Free-run');
    title('Identified hysteresis loops');
    sgtitle(f,label); writeFigure(f,folder,['free_run_' name],saveFig);
end

function saveComparisonHeatmap(values,name,cfg,folder,visibility,saveFig)
    % Same color limits across all six panels of a metric. Log10 coloring
    % makes small and large RMSE distinguishable; labels show raw values.
    isRMSE = startsWith(name,'RMSE');
    colored = values;
    if isRMSE
        colored = log10(max(values,realmin));
        colored(~isfinite(values) | values < 0) = NaN;
        scaleLabel = 'log10(RMSE)';
    else
        colored(~isfinite(values)) = NaN;
        scaleLabel = 'Fit (%)';
    end
    finiteValues = colored(isfinite(colored));
    if isempty(finiteValues), limits = [0 1];
    else, limits = [min(finiteValues) max(finiteValues)]; end
    if limits(1)==limits(2), limits = limits+[-0.5 0.5]; end
    f = newFigure(visibility,[100 100 1420 790]);
    tiledlayout(f,numel(cfg.methods),numel(cfg.activations), ...
        'TileSpacing','compact','Padding','compact');
    colormap(f,parula(256));
    for m = 1:numel(cfg.methods)
        for a = 1:numel(cfg.activations)
            ax = nexttile;
            C = colored(:,:,a,m); V = values(:,:,a,m);
            im = imagesc(ax,C,limits); im.AlphaData = isfinite(C);
            ax.Color = [0.85 0.85 0.85];
            ax.XTick = 1:numel(cfg.iterationLimits);
            ax.XTickLabel = string(cfg.iterationLimits);
            ax.YTick = 1:numel(cfg.layerSizes);
            ax.YTickLabel = string(cfg.layerSizes);
            xlabel(ax,'Iteration limit'); ylabel(ax,'Hidden neurons');
            title(ax,sprintf('%s | %s',char(cfg.methods(m)),char(cfg.activations(a))));
            cb = colorbar(ax); cb.Label.String = scaleLabel;
            for h = 1:size(V,1)
                for it = 1:size(V,2)
                    v = V(h,it);
                    if isnan(v), txt = 'NA'; ink = 'k';
                    elseif isinf(v), txt = sprintf('%g',v); ink = 'k';
                    else
                        if isRMSE, txt = sprintf('%.3g',v); else, txt = sprintf('%.1f',v); end
                        if (C(h,it)-limits(1))/diff(limits) < 0.55, ink = 'w'; else, ink = 'k'; end
                    end
                    text(ax,it,h,txt,'HorizontalAlignment','center', ...
                        'Color',ink,'FontSize',9,'FontWeight','bold');
                end
            end
        end
    end
    sgtitle(f,strrep(name,'_',' '));
    writeFigure(f,folder,['heatmap_' name],saveFig);
end
