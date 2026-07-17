% Initialization
clear; clc; close all;
load iris.mat

%% 1.3.1 Influence of hyperparameters and kernel parameters
disp('--- 1.3.1 Polynomial Kernel ---');
gam = 1; t = 1;
for degree = 1:5
    [alpha,b] = trainlssvm({Xtrain, Ytrain, 'c', gam, [t; degree], 'poly_kernel'});
    [Yht, Zt] = simlssvm({Xtrain, Ytrain, 'c', gam, [t; degree], 'poly_kernel'}, {alpha,b}, Xtest);
    err = sum(Yht ~= Ytest);
    fprintf('Degree: %d | Test Misclass: %d | Error Rate: %.2f%%\n', degree, err, (err/length(Ytest))*100);
end

disp('--- 1.3.1 RBF Kernel (Fix gam=1, Tune sig2) ---');
sig2list = [0.001, 0.01, 0.1, 1, 10, 100];
for sig2 = sig2list
    [alpha,b] = trainlssvm({Xtrain, Ytrain, 'c', gam, sig2, 'RBF_kernel'});
    [Yht, ~] = simlssvm({Xtrain, Ytrain, 'c', gam, sig2, 'RBF_kernel'}, {alpha,b}, Xtest);
    err = sum(Yht ~= Ytest);
    fprintf('sig2: %7.3f | Test Misclass: %d\n', sig2, err);
end

disp('--- 1.3.1 RBF Kernel (Fix sig2=1, Tune gam) ---');
sig2 = 1;
gamlist = [0.001, 0.01, 0.1, 1, 10, 100];
for g = gamlist
    [alpha,b] = trainlssvm({Xtrain, Ytrain, 'c', g, sig2, 'RBF_kernel'});
    [Yht, ~] = simlssvm({Xtrain, Ytrain, 'c', g, sig2, 'RBF_kernel'}, {alpha,b}, Xtest);
    err = sum(Yht ~= Ytest);
    fprintf('gam: %7.3f | Test Misclass: %d\n', g, err);
end

%% 1.3.3 Automatic parameter tuning
disp('--- 1.3.3 Automatic Parameter Tuning ---');
% Using Simplex
[gam_simp, sig2_simp, cost_simp] = tunelssvm({Xtrain, Ytrain, 'c', [], [], 'RBF_kernel'}, 'simplex', 'crossvalidatelssvm', {10, 'misclass'});
fprintf('Simplex -> gam: %.3f, sig2: %.3f, cost: %.3f\n', gam_simp, sig2_simp, cost_simp);

% Using Gridsearch
[gam_grid, sig2_grid, cost_grid] = tunelssvm({Xtrain, Ytrain, 'c', [], [], 'RBF_kernel'}, 'gridsearch', 'crossvalidatelssvm', {10, 'misclass'});
fprintf('Gridsearch -> gam: %.3f, sig2: %.3f, cost: %.3f\n', gam_grid, sig2_grid, cost_grid);

%% 1.3.4 Using ROC curves
disp('--- 1.3.4 ROC Curves ---');
[alpha, b] = trainlssvm({Xtrain, Ytrain, 'c', gam_grid, sig2_grid, 'RBF_kernel'});
[Yest, Ylatent] = simlssvm({Xtrain, Ytrain, 'c', gam_grid, sig2_grid, 'RBF_kernel'}, {alpha, b}, Xtest);
figure; roc(Ylatent, Ytest);
title('ROC Curve on Test Data');

%% 1.3.5 Bayesian framework
disp('--- 1.3.5 Bayesian Framework ---');
figure;
bay_modoutClass({Xtrain, Ytrain, 'c', gam_grid, sig2_grid}, 'figure');
title('Bayesian Posterior Probabilities (Tuned Parameters)');