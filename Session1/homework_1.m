% --- Section 2: Homework Problems ---
clear; clc; close all;

% List of datasets to process
datasets = {'ripley.mat', 'breast.mat', 'diabetes.mat'};

for d = 1:length(datasets)
    % 1. Load Data
    dname = datasets{d};
    load(dname);
    fprintf('\n========================================\n');
    fprintf('Processing %s\n', dname);
    fprintf('========================================\n');

    % 2. Visualization (PCA for dimensionality > 2)
    figure;
    if size(Xtrain, 2) > 2
        % Standardize before PCA
        X_norm = (Xtrain - mean(Xtrain)) ./ std(Xtrain);
        [coeff, score] = pca(X_norm);
        scatter(score(Ytrain==1, 1), score(Ytrain==1, 2), 'ro'); hold on;
        scatter(score(Ytrain==-1, 1), score(Ytrain==-1, 2), 'b*');
        title(sprintf('%s - PCA Projection (First 2 PCs)', dname));
        xlabel('Principal Component 1'); ylabel('Principal Component 2');
    else
        scatter(Xtrain(Ytrain==1, 1), Xtrain(Ytrain==1, 2), 'ro'); hold on;
        scatter(Xtrain(Ytrain==-1, 1), Xtrain(Ytrain==-1, 2), 'b*');
        title(sprintf('%s - 2D Scatter', dname));
        xlabel('Feature 1'); ylabel('Feature 2');
    end
    legend('Positive Class', 'Negative Class'); hold off;

    % 3. Model Tuning & Evaluation
    models = {'lin_kernel', 'poly_kernel', 'RBF_kernel'};
    colors = {'r', 'g', 'b'}; % Colors for ROC curves
    figure; hold on;
    title(sprintf('ROC Curves for %s', dname));

    for m = 1:length(models)
        kernel = models{m};
        fprintf('--- Tuning %s ---\n', kernel);

        % Tune hyperparameters using 10-fold cross-validation
        if strcmp(kernel, 'lin_kernel')
            [gam, ~, ~] = tunelssvm({Xtrain, Ytrain, 'c', [], [], kernel}, 'simplex', 'crossvalidatelssvm', {10, 'misclass'});
            sig2 = [];
        elseif strcmp(kernel, 'poly_kernel')
            % Tune gam, keep t=1 and degree=2 fixed as defaults if simplex only returns gam
            % Or extract based on the actual size of the returned vector
            tuned_params = tunelssvm({Xtrain, Ytrain, 'c', [], [1; 2], kernel}, ...
                                     'simplex', 'crossvalidatelssvm', {10, 'misclass'});
            
            gam = tuned_params(1);
            if length(tuned_params) >= 3
                t = tuned_params(2);
                degree = tuned_params(3);
            else
                % Fallback if simplex only optimized gam
                t = 1; 
                degree = 2;
                warning('Simplex only optimized gam; using default t and degree.');
            end
            sig2 = [t; degree];
        else
            [gam, sig2, ~] = tunelssvm({Xtrain, Ytrain, 'c', [], [], kernel}, 'gridsearch', 'crossvalidatelssvm', {10, 'misclass'});
        end

        % Train model with tuned parameters
        [alpha, b] = trainlssvm({Xtrain, Ytrain, 'c', gam, sig2, kernel});

        % Simulate on Test Set
        [Yest, Ylatent] = simlssvm({Xtrain, Ytrain, 'c', gam, sig2, kernel}, {alpha, b}, Xtest);

        % Calculate ROC (using a custom plot approach to overlay them)
        [Xroc, Yroc, ~, AUC] = perfcurve(Ytest, Ylatent, 1);
        plot(Xroc, Yroc, colors{m}, 'LineWidth', 2, 'DisplayName', sprintf('%s (AUC = %.3f)', strrep(kernel, '_', ' '), AUC));

        % Misclassification error
        err = sum(Yest ~= Ytest) / length(Ytest) * 100;
        fprintf('Test Error for %s: %.2f%%\n', kernel, err);
    end

    legend('Location', 'best');
    xlabel('False Positive Rate'); ylabel('True Positive Rate');
    hold off;
end