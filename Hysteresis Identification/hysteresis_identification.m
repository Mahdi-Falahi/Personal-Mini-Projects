
clear;
clc;
close all;

rng(42);

%% STEP 1: Bouc-Wen hysteresis simulation

% System parameters
A = 1;
beta = 0.5;
gamma = 0.5;
n = 2;
k = 0.3;
alpha = 1;

% Simulation parameters
Ts = 0.02;
T = 100;
t = (0:Ts:T)';
N = length(t);

% Sinusoidal excitation
u = 2*sin(2*pi*0.2*t);

% Input derivative
du = [diff(u)/Ts; 0];

% Initialize internal hysteretic state
z = zeros(N,1);

% Simulate hysteresis dynamics
for i = 1:N-1

    dz = A*du(i) ...
        - beta*abs(du(i))*abs(z(i))^(n-1)*z(i) ...
        - gamma*du(i)*abs(z(i))^n;

    z(i+1) = z(i) + Ts*dz; % forward euler integration

end

% Calculate system output
y = k*u + alpha*z;

%% Visualization

figure('Color','w');

subplot(2,2,1);
plot(t,u,'LineWidth',1.2);
xlabel('Time (s)');
ylabel('u');
title('System input');
grid on;

subplot(2,2,2);
plot(t,y,'LineWidth',1.2);
xlabel('Time (s)');
ylabel('y');
title('System output');
grid on;

subplot(2,2,3);
plot(t,z,'LineWidth',1.2);
xlabel('Time (s)');
ylabel('z');
title('Internal hysteretic state');
grid on;

subplot(2,2,4);
plot(u,y,'LineWidth',1.5);
xlabel('Input u');
ylabel('Output y');
title('Hysteresis loop');
grid on;

sgtitle('Bouc-Wen hysteresis model');


%% STEP 2: Generate training and testing data

% Sampling time
Ts = 0.02;

% Training dataset

t_train = (0:Ts:100)';

% Multisine excitation
u_train = 1.2*sin(2*pi*0.13*t_train) ...
        + 0.6*sin(2*pi*0.37*t_train) ...
        + 0.3*sin(2*pi*0.71*t_train);

% System response
y_train = simulateBoucWen(u_train, Ts);

% Testing dataset

t_test = (0:Ts:30)';

% Time-varying amplitude
amp = 0.5 + 1.5*t_test/t_test(end);

% Variable-amplitude sinusoidal excitation
u_test = amp.*sin(2*pi*0.2*t_test);

% System response
y_test = simulateBoucWen(u_test, Ts);

% Visualize datasets

figure('Color','w');

subplot(2,2,1);
plot(t_train,u_train);
hold on;
plot(t_train,y_train);
xlabel('Time (s)');
legend('Input','Output');
title('Training data');
grid on;

subplot(2,2,2);
plot(u_train,y_train);
xlabel('Input');
ylabel('Output');
title('Training hysteresis');
grid on;

subplot(2,2,3);
plot(t_test,u_test);
hold on;
plot(t_test,y_test);
xlabel('Time (s)');
legend('Input','Output');
title('Testing data');
grid on;

subplot(2,2,4);
plot(u_test,y_test);
xlabel('Input');
ylabel('Output');
title('Testing hysteresis');
grid on;


%% STEP 3: Neural network identification

% Construct training regressors
X_train = [u_train(2:end), ...
           u_train(1:end-1), ...
           y_train(1:end-1)];

% Construct training targets
Y_train = y_train(2:end);

% Train the neural network
net = fitrnet(X_train, Y_train, ...
    'LayerSizes', 10, ...
    'Activations', 'tanh', ...
    'Standardize', true, ...
    'Lambda', 0, ...
    'IterationLimit', 3000);

% Calculate predictions on training data
Y_train_pred = predict(net, X_train);

% Calculate training error
e_train = Y_train - Y_train_pred;

RMSE_train = sqrt(mean(e_train.^2));

% Display results
fprintf('Training RMSE: %.6f\n', RMSE_train);

disp(net.ConvergenceInfo);

% Visualize training performance

figure('Color','w');

subplot(2,1,1);
plot(t_train(2:end), Y_train, 'b');
hold on;
plot(t_train(2:end), Y_train_pred, 'r--');
xlabel('Time (s)');
ylabel('Output');
legend('Actual','Predicted');
title('Neural network training performance');
grid on;
xlim([0 20]);

subplot(2,1,2);
plot(t_train(2:end), e_train);
xlabel('Time (s)');
ylabel('Prediction error');
title('Training error');
grid on;


%% STEP 4: One-step-ahead prediction

% Construct testing regressors
X_test = [u_test(2:end), ...
          u_test(1:end-1), ...
          y_test(1:end-1)];

% Actual testing targets
Y_test = y_test(2:end);

% Neural network predictions
Y_test_pred = predict(net, X_test);

% Prediction error
e_test = Y_test - Y_test_pred;

% Performance metrics
RMSE_test = sqrt(mean(e_test.^2));

Fit_test = 100 * (1 - norm(e_test) / ...
    norm(Y_test - mean(Y_test)));

% Display results
fprintf('\nOne-step prediction results:\n');
fprintf('Training RMSE: %.6f\n', RMSE_train);
fprintf('Testing RMSE:  %.6f\n', RMSE_test);
fprintf('Testing fit:   %.2f %%\n', Fit_test);

% Visualize one-step prediction

figure('Color','w');

subplot(3,1,1);
plot(t_test(2:end), Y_test, 'b', 'LineWidth', 1.2);
hold on;
plot(t_test(2:end), Y_test_pred, 'r--');
xlabel('Time (s)');
ylabel('Output');
legend('Actual','Predicted');
title('One-step-ahead prediction');
grid on;

subplot(3,1,2);
plot(t_test(2:end), e_test);
xlabel('Time (s)');
ylabel('Prediction error');
title('One-step prediction error');
grid on;

subplot(3,1,3);
plot(u_test(2:end), Y_test, 'b', 'LineWidth', 1.5);
hold on;
plot(u_test(2:end), Y_test_pred, 'r--');
xlabel('Input');
ylabel('Output');
legend('Actual','Predicted');
title('Hysteresis loop reconstruction');
grid on;

% Naive persistence model
Y_naive = y_test(1:end-1);

RMSE_naive = sqrt(mean((Y_test - Y_naive).^2));

fprintf('Naive model RMSE: %.6f\n', RMSE_naive);

fprintf('RMSE improvement: %.2f %%\n', ...
    100*(1 - RMSE_test/RMSE_naive));


%% STEP 5: Free-run simulation

N_test = length(u_test);

% Initialize predicted output
y_free = zeros(N_test,1);

% Known initial output
y_free(1) = y_test(1);

% Recursive simulation
for i = 2:N_test

    % Construct network input
    X_free = [u_test(i), ...
              u_test(i-1), ...
              y_free(i-1)];

    % Predict current output
    y_free(i) = predict(net, X_free);

end

% Calculate performance metrics

e_free = y_test(2:end) - y_free(2:end);

RMSE_free = sqrt(mean(e_free.^2));

Fit_free = 100 * (1 - norm(e_free) / ...
    norm(Y_test - mean(Y_test)));

% Display results
fprintf('\nFree-run simulation results:\n');
fprintf('Free-run RMSE:  %.6f\n', RMSE_free);
fprintf('Free-run fit:   %.2f %%\n', Fit_free);

fprintf('\nComparison:\n');
fprintf('One-step RMSE:  %.6f\n', RMSE_test);
fprintf('Free-run RMSE:  %.6f\n', RMSE_free);
fprintf('Error ratio:    %.2f\n', ...
    RMSE_free/RMSE_test);

% Visualize free-run simulation

figure('Color','w');

subplot(3,1,1);
plot(t_test,y_test,'b','LineWidth',1.5);
hold on;
plot(t_test,y_free,'r--','LineWidth',1.2);
xlabel('Time (s)');
ylabel('Output');
legend('Actual','Free-run');
title('Free-run simulation');
grid on;

subplot(3,1,2);
plot(t_test(2:end),e_free);
xlabel('Time (s)');
ylabel('Simulation error');
title('Free-run simulation error');
grid on;

subplot(3,1,3);
plot(u_test,y_test,'b','LineWidth',1.5);
hold on;
plot(u_test,y_free,'r--','LineWidth',1.2);
xlabel('Input');
ylabel('Output');
legend('Actual','Free-run');
title('Identified hysteresis loops');
grid on;

%% the generator function
function y = simulateBoucWen(u, Ts)

    % System parameters
    A = 1;
    beta = 0.5;
    gamma = 0.5;
    n = 2;
    k = 0.3;
    alpha = 1;

    % Initialization
    N = length(u);
    z = zeros(N,1);
    du = [diff(u)/Ts; 0];

    % Simulate hysteresis dynamics
    for i = 1:N-1

        dz = A*du(i) ...
            - beta*abs(du(i))*abs(z(i))^(n-1)*z(i) ...
            - gamma*du(i)*abs(z(i))^n;

        z(i+1) = z(i) + Ts*dz;

    end

    % System output
    y = k*u + alpha*z;

end
