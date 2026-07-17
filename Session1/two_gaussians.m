% Toy Problem
%
% An artificial dataset is constructed from two classes of Gaussians 
% with the same covariance matrices

X1 = randn (50 ,2) + 1;
X2 = randn (51 ,2) - 1;

% Corresponding class labels

Y1 = ones (50 ,1);
Y2 = - ones (51 ,1);

% Combine data for empirical calculations
X = [X1; X2];
y = [Y1; Y2];

% --- 2. Empirical LDA Calculations ---
n1 = size(X1,1);
n2 = size(X2,1);
mu1 = mean(X1,1).';
mu2 = mean(X2,1).';
S1 = cov(X1);
S2 = cov(X2);

% Pooled covariance
Sigma = ((n1-1)*S1 + (n2-1)*S2) / (n1 + n2 - 2);

% Priors
pi1 = n1 / (n1 + n2);
pi2 = n2 / (n1 + n2);

% LDA coefficients
w = Sigma \ (mu1 - mu2);
w0 = -0.5*(mu1.'*(Sigma\mu1) - mu2.'*(Sigma\mu2)) + log(pi1/pi2);


% --- 3. Plotting ---
figure;
hold on; axis equal;

% Scatter plots
scatter(X1(:,1), X1(:,2), 40, 'r', 'o', 'filled');
scatter(X2(:,1), X2(:,2), 40, 'b', 's', 'filled');

% Theoretical Bayes Boundary: x2 = -x1
x_val = linspace(min(X(:,1))-1, max(X(:,1))+1, 200);
y_theo = -x_val;
plot(x_val, y_theo, 'g--', 'LineWidth', 2);

% Empirical LDA Boundary: w1*x1 + w2*x2 + w0 = 0
y_emp = -(w(1)/w(2))*x_val - w0/w(2);
plot(x_val, y_emp, 'k-', 'LineWidth', 1.5);

% Formatting
xlabel('Feature X_1');
ylabel('Feature X_2');
title('Classification of Two Gaussian Distributions');
legend('Class 1', 'Class 2', 'Theoretical Bayes Boundary', 'Empirical LDA Boundary', 'Location', 'Best');
grid on;
hold off;