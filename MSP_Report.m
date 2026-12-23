%% ============================================================
%  Linear Kalman Filter for Phase-Noise Tracking
%  Random-walk phase model, NO EKF
%
%  State:       theta_k = theta_{k-1} + w_k,   w_k ~ N(0, Q)
%  Observation: z_k     = theta_k     + n_k,   n_k ~ N(0, R)
% ============================================================
clear; clc; close all;

%% ---------- 1. Parameters ----------
N      = 2000;       % number of samples
Q      = 1e-3;       % process-noise variance (phase random-walk rate)
R      = 1e-2;       % observation-noise variance (phase detector noise)
theta0 = 0;          % initial true phase

rng('default');      % reproducible random numbers (startup configuration)

%% ---------- 2. True phase (random walk) ----------
theta_true = zeros(1, N);
theta_true(1) = theta0;
w = sqrt(Q) * randn(1, N);
for k = 2:N
    theta_true(k) = theta_true(k-1) + w(k);
end

%% ---------- 3. Noisy phase observations ----------
v = sqrt(R) * randn(1, N);
z = theta_true + v;                  % z_k = theta_k + n_k

%% ---------- 4. Scalar Kalman filter ----------
theta_hat = zeros(1, N);             % posterior mean  theta_{k|k}
P         = zeros(1, N);             % posterior var   P_{k|k}
K_gain    = zeros(1, N);             % Kalman gain

% Initialization (k = 1, prior)
theta_hat(1) = 0;                    % initial guess
P(1)         = 1;                    % initial uncertainty P_0

% First update at k = 1 (true first gain, not 0)
S1           = P(1) + R;             % innovation variance
K_gain(1)    = P(1) / S1;            % K_1 = P_0/(P_0+R) ~ 0.990
innov1       = z(1) - theta_hat(1);
theta_hat(1) = theta_hat(1) + K_gain(1) * innov1;
P(1)         = (1 - K_gain(1)) * P(1);   % P_{1|1}

% Recursion for k = 2..N
for k = 2:N
    % ---- Predict ----
    theta_pred = theta_hat(k-1);         % F = 1
    P_pred     = P(k-1) + Q;             % P_{k|k-1}

    % ---- Update ----
    innov        = z(k) - theta_pred;    % innovation nu_k
    S            = P_pred + R;           % innovation variance
    K            = P_pred / S;           % Kalman gain
    theta_hat(k) = theta_pred + K * innov;
    P(k)         = (1 - K) * P_pred;
    K_gain(k)    = K;
end

%% ---------- 5. Evaluation ----------
err_kf  = theta_hat - theta_true;
err_obs = z - theta_true;
rms_kf  = sqrt(mean(err_kf.^2));
rms_obs = sqrt(mean(err_obs.^2));

% ---- Theoretical steady state (CORRECT scalar Riccati) ----
% Fixed point of the POSTERIOR variance P_{k|k}:
P_inf      = (-Q + sqrt(Q^2 + 4*Q*R)) / 2;
% Fixed point of the PRIOR (predicted) variance P_{k|k-1}:
P_pred_inf = P_inf + Q;
% Steady-state Kalman gain:
K_inf      = P_pred_inf / (P_pred_inf + R);

fprintf('Observation-noise std (sqrt(R)) : %.4f rad\n', sqrt(R));
fprintf('Kalman RMS error               : %.4f rad\n', rms_kf);
fprintf('Observation RMS error          : %.4f rad\n', rms_obs);
fprintf('Noise suppression              : %.2f dB\n', ...
        20*log10(rms_obs/rms_kf));
fprintf('Theoretical P_inf (posterior)  : %.6e\n', P_inf);
fprintf('Theoretical P_pred_inf (prior) : %.6e\n', P_pred_inf);
fprintf('Theoretical K_inf              : %.4f\n', K_inf);
fprintf('Theoretical steady-state RMS   : %.4f rad\n', sqrt(P_inf));
fprintf('P(end) - P_inf                 : %.3e\n', P(end) - P_inf);
fprintf('K(end) - K_inf                 : %.3e\n', K_gain(end) - K_inf);

%% ---------- 6. Figure 1: Tracking + convergence ----------
figure('Name','Kalman Phase-Noise Tracker','Color','w');

% (a) Tracking
subplot(3,1,1);
plot(1:N, theta_true, 'k', 'LineWidth', 1.2); hold on;
plot(1:N, z, '.', 'Color', [0.75 0.75 0.75]);
plot(1:N, theta_hat, 'b', 'LineWidth', 1.4);
legend('true phase','noisy observation','Kalman estimate','Location','best');
xlabel('sample k'); ylabel('phase (rad)');
title('Phase tracking: Kalman estimate vs. noisy observation');
grid on;

% (b) Posterior variance, first 20 samples, log scale
subplot(3,1,2);
semilogy(1:20, P(1:20), 'r-o', 'LineWidth', 1.4, 'MarkerSize', 4); hold on;
yline(P_inf, 'k--', 'LineWidth', 1.2);
legend('P_{k|k}', sprintf('P_\\infty = %.2e', P_inf), ...
       'Location','northeast');
xlim([1 20]); grid on;
xlabel('sample k'); ylabel('P_{k|k} (log scale)');
title('Convergence of posterior uncertainty (first 20 samples)');

% (c) Kalman gain, first 20 samples
subplot(3,1,3);
plot(1:20, K_gain(1:20), 'm-o', 'LineWidth', 1.4, 'MarkerSize', 4); hold on;
yline(K_inf, 'k--', 'LineWidth', 1.2);
legend('K_k', sprintf('K_\\infty = %.3f', K_inf), ...
       'Location','northeast');
xlim([1 20]); ylim([0 1.05]); grid on;
xlabel('sample k'); ylabel('K_k');
title('Convergence of Kalman gain (first 20 samples)');

%% ---------- 7. Figure 2: Error comparison ----------
figure('Name','Error Comparison','Color','w');
plot(1:N, err_obs, '.', 'Color', [0.8 0.8 0.8]); hold on;
plot(1:N, err_kf, 'b', 'LineWidth', 1.1);
legend('observation error','Kalman estimation error','Location','best');
xlabel('sample k'); ylabel('phase error (rad)');
title('Estimation error: Kalman vs. raw observation');
grid on;