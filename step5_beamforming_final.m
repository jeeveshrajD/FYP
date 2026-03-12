%% ============================================================
%  STEP 5 — ADAPTIVE EMF-AWARE BEAMFORMING  (ONLINE SIMULATION)
%
%  Written for YOUR actual CSV column names:
%    site_id        → string  e.g. 'site_000'
%    theta_deg      → azimuth angle  (-180 to +180)
%    phi_deg        → elevation angle (-10, 0, +10)
%    hour_index     → hour of day (0-23)
%    p_hat          → ML predicted probability
%    U_conformal    → conformal upper bound
%    is_protected_ml→ ML decision (1=protected, 0=safe)
%
%  Requires: Phased Array System Toolbox
%  Tested  : MATLAB R2024b
%% ============================================================

clear; clc; close all;

%% ─────────────────────────────────────────────────────────────
%  SECTION 1 — SYSTEM PARAMETERS
%% ─────────────────────────────────────────────────────────────
fc         = 3.5e9;
c          = physconst('LightSpeed');
lambda     = c / fc;
N          = 16;               % Array elements
d          = 0.5 * lambda;     % Half-wavelength spacing
P_tx       = 1.0;              % Transmit power [W]
eta0       = 377;              % Free-space impedance [Ohm]
E_LIMIT    = 86.8;             % IEEE C95.1-2019 E-field limit [V/m]
NULL_DEPTH = 0.035682;         % LCMV null voltage amplitude (-29 dB)
WORD_BITS  = 16;               % Fixed-point word bits
FRAC_BITS  = 12;               % Fixed-point fraction bits
EL_VALS    = [-10, 0, 10];     % Elevation angles [deg]

% Key constraint: a 16-element ULA has N degrees of freedom.
% Reserve 2 DOF (user mainlobe + power normalization).
% Maximum usable null constraints = N - 2 = 14.
MAX_NULLS  = N - 2;            % = 14

%% ─────────────────────────────────────────────────────────────
%  SECTION 2 — LOAD CSV
%% ─────────────────────────────────────────────────────────────
csv_path = fullfile('outputs', 'step4_pas_predictions.csv');
if ~isfile(csv_path)
    error('File not found: %s\nSet MATLAB working directory to J:\\Projects\\fyp', csv_path);
end

T = readtable(csv_path, 'TextType', 'string');
fprintf('Loaded: %d rows x %d columns\n', height(T), width(T));
fprintf('Columns: %s\n\n', strjoin(T.Properties.VariableNames, ' | '));

% Rename columns to standard names
T.Properties.VariableNames{'theta_deg'}  = 'az_deg';
T.Properties.VariableNames{'phi_deg'}    = 'el_deg';
T.Properties.VariableNames{'hour_index'} = 'hour';

% Convert site_id from 'site_000' string to integer 0
T.site_num = double(extractAfter(T.site_id, 'site_'));

fprintf('Available sites : %s\n', num2str(unique(T.site_num)'));
fprintf('Available hours : %s\n', num2str(unique(T.hour)'));
fprintf('Protected rows  : %d / %d\n\n', sum(T.is_protected_ml), height(T));

%% ─────────────────────────────────────────────────────────────
%  SECTION 3 — CHOOSE SCENARIO
%  Change TARGET_SITE (0-14) and TARGET_HOUR (0-23)
%% ─────────────────────────────────────────────────────────────
TARGET_SITE = 0;   % site_id number
TARGET_HOUR = 9;   % hour_index (9 = 09:00, school peak)

mask    = (T.site_num == TARGET_SITE) & (T.hour == TARGET_HOUR);
T_scene = T(mask, :);

if height(T_scene) == 0
    fprintf('Available sites : %s\n', num2str(unique(T.site_num)'));
    fprintf('Available hours : %s\n', num2str(unique(T.hour)'));
    error('No rows for site=%d hour=%d. Change TARGET_SITE / TARGET_HOUR.', ...
          TARGET_SITE, TARGET_HOUR);
end
fprintf('--- site_%03d | hour=%d | %d rows ---\n', ...
        TARGET_SITE, TARGET_HOUR, height(T_scene));

%% ─────────────────────────────────────────────────────────────
%  SECTION 4 — USER DIRECTION
%  For a ULA, broadside (0 deg) gives maximum array gain.
%  This is the direction we want to SERVE (the user beam).
%  You can change this to any value between -180 and +180.
%% ─────────────────────────────────────────────────────────────
theta_user = 0;   % User/target direction [deg]  (0 = broadside = max gain)

fprintf('User direction   : %.1f deg (broadside)\n', theta_user);

%% ─────────────────────────────────────────────────────────────
%  SECTION 5 — EXTRACT AND SELECT PAS DIRECTIONS
%
%  KEY FIX: The protected directions may be scattered all around
%  the azimuth circle (not one small cluster). We cannot null all
%  of them — we are limited to MAX_NULLS = N-2 = 14 constraints.
%
%  Strategy: pick the MAX_NULLS highest-risk protected directions
%  (ranked by p_hat, then by risk_score_norm).
%  This focuses nulls where the ML model is most confident.
%% ─────────────────────────────────────────────────────────────
pas_mask = (T_scene.is_protected_ml == 1) & (T_scene.el_deg == 0);
T_pas    = T_scene(pas_mask, :);

fprintf('Total protected dirs at el=0 : %d\n', height(T_pas));

if height(T_pas) == 0
    % No protected directions — pure steered beam
    null_angles  = [];
    T_selected   = T_pas([], :);
    fprintf('No protected directions — steered beam only.\n');
elseif height(T_pas) <= MAX_NULLS
    % All protected dirs fit within DOF budget
    T_selected  = sortrows(T_pas, 'p_hat', 'descend');
    null_angles = T_selected.az_deg';
    fprintf('Using all %d protected dirs (within %d DOF budget)\n', ...
            height(T_pas), MAX_NULLS);
else
    % Too many protected dirs — select top MAX_NULLS by p_hat
    T_sorted    = sortrows(T_pas, 'p_hat', 'descend');
    T_selected  = T_sorted(1:MAX_NULLS, :);
    null_angles = T_selected.az_deg';
    fprintf('Truncated: %d protected dirs -> top %d by p_hat\n', ...
            height(T_pas), MAX_NULLS);
    fprintf('Dropped lowest-risk dirs: %s deg\n', ...
            num2str(T_sorted.az_deg(MAX_NULLS+1:end)'));
end

if ~isempty(null_angles)
    fprintf('Null constraint angles: %s deg\n', num2str(null_angles));
end

% PAS zone bounds for visualisation (using selected nulls)
if isempty(null_angles)
    pas_lo = 0; pas_hi = 0;
else
    pas_lo = min(null_angles) - 5;
    pas_hi = max(null_angles) + 5;
end

%% ─────────────────────────────────────────────────────────────
%  SECTION 6 — ARRAY AND STEERING VECTOR
%% ─────────────────────────────────────────────────────────────
array = phased.ULA('NumElements', N, 'ElementSpacing', d);
sv    = phased.SteeringVector('SensorArray', array, ...
                               'IncludeElementResponse', false);

%% ─────────────────────────────────────────────────────────────
%  SECTION 7 — LCMV BEAMFORMER
%  w = R^{-1} C (C^H R^{-1} C)^{-1} f
%  R = I (white noise model)
%  C columns: [user_steering | null_steering_1 | ... | null_steering_K]
%  f = [1; NULL_DEPTH; ...; NULL_DEPTH]
%% ─────────────────────────────────────────────────────────────
n_nulls = numel(null_angles);

if n_nulls == 0
    % Pure steered beam, no nulls needed
    w_lcmv = conj(sv(fc, theta_user))';
    w_lcmv = w_lcmv / norm(w_lcmv);
    fprintf('No nulls — maximum ratio beamforming toward %.1f deg\n', theta_user);
else
    % Build constraint matrix: first column = user, rest = nulls
    all_constraint_angles = [theta_user, null_angles];
    C     = sv(fc, all_constraint_angles);        % N x (1+n_nulls)
    f     = [1; NULL_DEPTH * ones(n_nulls, 1)];   % (1+n_nulls) x 1
    R_inv = eye(N);                                % White noise: R=I

    % Check conditioning before solving
    C_gram = C' * R_inv * C;    % (1+n_nulls) x (1+n_nulls)
    rcond_val = rcond(C_gram);
    fprintf('Constraint matrix condition (rcond): %.2e\n', rcond_val);

    if rcond_val < 1e-12
        fprintf('WARNING: Matrix ill-conditioned (rcond=%.2e)\n', rcond_val);
        fprintf('         Adding diagonal regularisation (Tikhonov)\n');
        % Tikhonov regularisation: (C^H C + delta*I)^{-1}
        delta   = 1e-4 * trace(C_gram) / size(C_gram,1);
        CRCinv  = (C_gram + delta * eye(1+n_nulls)) \ eye(1+n_nulls);
    else
        CRCinv  = C_gram \ eye(1+n_nulls);
    end

    w_lcmv = (R_inv * C * CRCinv * f)';
    w_lcmv = w_lcmv / norm(w_lcmv);
end

%% ─────────────────────────────────────────────────────────────
%  SECTION 8 — FIXED-POINT QUANTIZATION
%% ─────────────────────────────────────────────────────────────
w_fpga    = fi(w_lcmv, 1, WORD_BITS, FRAC_BITS);
w_quant   = double(w_fpga);
quant_err = max(abs(w_lcmv - w_quant));
fprintf('Quant error (max): %.2e  bound: %.2e\n', quant_err, 2^(-FRAC_BITS));

%% ─────────────────────────────────────────────────────────────
%  SECTION 9 — COMPUTE PATTERN (all 3 elevations)
%% ─────────────────────────────────────────────────────────────
az_fine = -180 : 0.5 : 180;
gain_dB = zeros(numel(az_fine), 3);

for k = 1:3
    [pval, ~] = pattern(array, fc, az_fine, EL_VALS(k), ...
                        'Weights', w_quant(:), ...
                        'PropagationSpeed', c, ...
                        'Type', 'powerdb');
    gain_dB(:, k) = pval(:);
end

% Convert to E-field [V/m]
% E = sqrt( P_tx * G_linear * eta0 / A_eff )
A_eff   = lambda^2 / (4*pi);
G_lin   = 10 .^ (gain_dB / 10);
E_field = sqrt(P_tx .* G_lin .* eta0 ./ A_eff);

%% ─────────────────────────────────────────────────────────────
%  SECTION 10 — COMPLIANCE CHECK
%% ─────────────────────────────────────────────────────────────
if n_nulls > 0
    % Check E-field across the selected null angles ±5 deg
    null_check_lo = min(null_angles) - 5;
    null_check_hi = max(null_angles) + 5;
    pas_idx       = (az_fine >= null_check_lo) & (az_fine <= null_check_hi);

    if any(pas_idx)
        max_E_in_PAS = max(max(E_field(pas_idx, :)));
        max_dB_PAS   = max(max(gain_dB(pas_idx, :)));
    else
        max_E_in_PAS = 0; max_dB_PAS = -inf;
    end
else
    max_E_in_PAS = 0; max_dB_PAS = -inf;
end

[~, user_idx] = min(abs(az_fine - theta_user));
user_gain_dB  = gain_dB(user_idx, 2);
user_E        = E_field(user_idx, 2);
compliance    = (max_E_in_PAS <= E_LIMIT);

%% ─────────────────────────────────────────────────────────────
%  SECTION 11 — PRINT REPORT
%% ─────────────────────────────────────────────────────────────
fprintf('\n==============================================\n');
fprintf('   STEP 5 - BEAMFORMING COMPLIANCE REPORT   \n');
fprintf('==============================================\n');
fprintf('Band         : 5G n78 (%.1f GHz)\n', fc/1e9);
fprintf('Array        : %d-element ULA, lambda/2 spacing\n', N);
fprintf('Scenario     : site_%03d / hour_index=%d\n', TARGET_SITE, TARGET_HOUR);
fprintf('User dir     : %.1f deg  |  Gain = %.2f dB  |  E = %.4f V/m\n', ...
        theta_user, user_gain_dB, user_E);
fprintf('DOF budget   : %d total | 1 user | %d nulls | (max=%d)\n', ...
        1+n_nulls, n_nulls, MAX_NULLS);
if n_nulls > 0
    fprintf('Null angles  : %s deg\n', num2str(null_angles));
    fprintf('Max E at nulls: %.4f V/m  (limit = %.1f V/m)\n', ...
            max_E_in_PAS, E_LIMIT);
    fprintf('Null depth   : %.4f  (%.1f dB)\n', NULL_DEPTH, 20*log10(NULL_DEPTH));
end
fprintf('Quant error  : %.2e  (bound = %.2e)\n', quant_err, 2^(-FRAC_BITS));
if compliance
    fprintf('Compliance   : PASSED (IEEE C95.1-2019)\n');
else
    fprintf('Compliance   : FAILED (%.4f V/m exceeds %.1f V/m)\n', ...
            max_E_in_PAS, E_LIMIT);
end
fprintf('==============================================\n\n');

%% ─────────────────────────────────────────────────────────────
%  SECTION 12 — 4-PANEL FIGURE
%% ─────────────────────────────────────────────────────────────
el_colors = {'#0072BD', '#D95319', '#77AC30'};
fig = figure('Name','Step5 EMF-Aware Beamforming','Color','w','Position',[50 50 1200 800]);

% ── Panel 1: Polar (el=0) ────────────────────────────────────
subplot(2,2,1);
polarpattern(az_fine, gain_dB(:,2));
title(sprintf('Radiation Pattern  el=0°\nUser: %.0f°   Nulls: %d directions', ...
      theta_user, n_nulls), 'FontSize', 10);

% ── Panel 2: Rectangular gain all elevations ─────────────────
ax2 = subplot(2,2,2); hold(ax2,'on'); grid(ax2,'on');
for k = 1:3
    plot(ax2, az_fine, gain_dB(:,k), 'LineWidth', 1.5, ...
         'Color', el_colors{k}, 'DisplayName', sprintf('el=%+d°', EL_VALS(k)));
end
% Mark each individual null direction
for k = 1:n_nulls
    xline(ax2, null_angles(k), 'r:', 'LineWidth', 1, 'HandleVisibility', 'off');
end
plot(ax2, theta_user, user_gain_dB, 'go', 'MarkerSize', 9, ...
     'MarkerFaceColor', 'g', 'DisplayName', 'User dir');
yline(ax2, 20*log10(NULL_DEPTH), 'r--', 'LineWidth', 1.5, ...
      'Label', sprintf('Null target %.0f dB', 20*log10(NULL_DEPTH)), ...
      'HandleVisibility', 'off');
title(ax2, 'Array Gain — All Elevations');
xlabel(ax2, 'Azimuth (deg)'); ylabel(ax2, 'Gain (dB)');
xlim(ax2, [-180 180]); ylim(ax2, [-60 10]);
legend(ax2, 'Location', 'best', 'FontSize', 8);

% ── Panel 3: E-field V/m ─────────────────────────────────────
ax3 = subplot(2,2,3); hold(ax3,'on'); grid(ax3,'on');
for k = 1:3
    plot(ax3, az_fine, E_field(:,k), 'LineWidth', 1.5, ...
         'Color', el_colors{k}, 'DisplayName', sprintf('el=%+d°', EL_VALS(k)));
end
for k = 1:n_nulls
    xline(ax3, null_angles(k), 'r:', 'LineWidth', 1, 'HandleVisibility', 'off');
end
yline(ax3, E_LIMIT, 'r-', 'LineWidth', 2.5, 'HandleVisibility', 'off');
text(ax3, 0, E_LIMIT*1.03, sprintf('Limit %.1f V/m (IEEE C95.1)', E_LIMIT), ...
     'Color', 'r', 'FontSize', 9, 'HorizontalAlignment', 'center');
title(ax3, 'E-Field Magnitude [V/m]  —  IEEE C95.1-2019');
xlabel(ax3, 'Azimuth (deg)'); ylabel(ax3, 'E-Field (V/m)');
xlim(ax3, [-180 180]);
ylim(ax3, [0, max(max(E_field))*1.15]);
legend(ax3, 'Location', 'best', 'FontSize', 8);

% ── Panel 4: Beamformer weights ───────────────────────────────
ax4 = subplot(2,2,4); hold(ax4,'on'); grid(ax4,'on');
bar(ax4, (1:N)-0.2, real(w_quant), 0.35, ...
    'FaceColor', [0 0.447 0.741], 'DisplayName', 'Real (fixed-pt)');
bar(ax4, (1:N)+0.2, imag(w_quant), 0.35, ...
    'FaceColor', [0.85 0.325 0.098], 'DisplayName', 'Imag (fixed-pt)');
plot(ax4, 1:N, real(w_lcmv), 'b--', 'LineWidth', 1.5, 'DisplayName', 'Real (double)');
plot(ax4, 1:N, imag(w_lcmv), 'r--', 'LineWidth', 1.5, 'DisplayName', 'Imag (double)');
title(ax4, sprintf('LCMV Weights  —  %d-bit Fixed-Point vs Double', WORD_BITS));
xlabel(ax4, 'Element Index'); ylabel(ax4, 'Weight Amplitude');
xlim(ax4, [0.5 N+0.5]);
legend(ax4, 'Location', 'best', 'FontSize', 7);

% Supertitle
if compliance; st = 'COMPLIANCE: PASSED ✓'; else; st = 'COMPLIANCE: FAILED ✗'; end
sgtitle(fig, sprintf('EMF Beamforming  |  site_%03d  |  hour=%d  |  %s', ...
        TARGET_SITE, TARGET_HOUR, st), 'FontSize', 13, 'FontWeight', 'bold');

%% ─────────────────────────────────────────────────────────────
%  SECTION 13 — SAVE
%% ─────────────────────────────────────────────────────────────
out_file = fullfile('outputs', ...
    sprintf('step5_site%03d_hour%02d.png', TARGET_SITE, TARGET_HOUR));
exportgraphics(fig, out_file, 'Resolution', 150);
fprintf('Saved: %s\n', out_file);
