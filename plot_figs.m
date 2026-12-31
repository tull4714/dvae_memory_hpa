function plot_figs(which_fig, level)
% PLOT_FIGS  논문의 Fig. 2(모델링 오차)와 Fig. 3(출력 스펙트럼)을 결과 파일에서 다시 그린다.
%
% 위치: MP-DPD+TCN 폴더 (weblab_model_summary.csv와 TIME Remote User 폴더가 있는 곳)
%
% 사용
%   plot_figs          두 그림 모두
%   plot_figs(2)       Fig. 2만  -> fig2_rf.pdf
%   plot_figs(3)       Fig. 3만  -> fig3_psd.pdf        (24.8 dBm)
%   plot_figs(3, 2)    Fig. 3을 26.2 dBm 측정으로 -> fig3_psd_level2.pdf
%
% 추가 도구상자는 필요 없다. MATLAB R2020a 이상에서 PDF(벡터)로 저장한다.

if nargin < 1 || isempty(which_fig), which_fig = [2 3]; end
if nargin < 2, level = 1; end
if ~all(ismember(which_fig, [2 3])), error('첫 번째 값은 2, 3 또는 [2 3]입니다.'); end
if ~any(level == [1 2]), error('두 번째 값은 1(24.8 dBm) 또는 2(26.2 dBm)입니다.'); end

% ------------------------------ 설정 ------------------------------
S.WIDTH  = 8.9;                    % 그림 폭 (cm). IEEE 한 단
S.HEIGHT = 6.2;                    % 그림 높이 (cm)
S.FONT   = 'Times New Roman';
S.SIZE   = 9;                     % 글자 크기 (pt)
S.BLUE   = [0.00 0.00 0.75];       % TCN
S.ORANGE = [0.85 0.43 0.00];       % MLP
S.RED    = [0.75 0.00 0.00];
S.GRAY   = [0.50 0.50 0.50];
S.here   = fileparts(mfilename('fullpath'));
if isempty(S.here), S.here = pwd; end
% ------------------------------------------------------------------
if any(which_fig == 2), fig2(S); end
if any(which_fig == 3), fig3(S, level); end
end

% =====================================================================
function fig2(S)
% 보는 구간의 길이에 따른 PA 모델링 오차 (최대 진폭 1.0, 3회 평균)
T = read_csv(fullfile(S.here, 'weblab_model_summary.csv'));
% 모델 이름과 보는 구간(샘플 수)
mlp = {'mlp8', 9; 'mlp16', 17; 'mlp32', 33; 'mlp62', 63};
tcn = {'tcn30', 31; 'tcn62', 63; 'tcn126', 127; 'tcn510', 511};
c = {mlp,  3000, S.RED, '--', '^', 'w',      'MLP, 3,000 MACs'
     mlp, 10000, S.RED, '-',  '^', S.RED, 'MLP, 10,000 MACs'
     tcn,  3000, S.BLUE,   '--', 'o', 'w',      'TCN, 3,000 MACs'
     tcn, 10000, S.BLUE,   '-',  'o', S.BLUE,   'TCN, 10,000 MACs'};
[f, ax] = new_figure(S, 'Fig. 2');
h = zeros(1, size(c, 1)); h = num2cell(h);
for i = 1:size(c, 1)
    m = c{i,1}; y = zeros(size(m, 1), 1);
    for k = 1:numel(y)
        r = strcmp(T.level, 'p100') & strcmp(T.model, m{k,1}) & str2double(T.budget) == c{i,2};
        if sum(r) ~= 1, error('CSV에서 %s (%d MAC)을 찾지 못했습니다.', m{k,1}, c{i,2}); end
        y(k) = str2double(T.nmse_mean{r});
    end
    x = cell2mat(m(:,2));
    h{i} = plot(ax, x, y, 'LineStyle', c{i,4}, 'Marker', c{i,5}, 'Color', c{i,3}, ...
                'MarkerFaceColor', c{i,6}, 'MarkerSize', 4.5, 'LineWidth', 1);
    fprintf('%-18s', c{i,7}); fprintf('  %d: %.2f', [x y].'); fprintf('\n');
end
set(ax, 'XScale', 'log', 'XTick', [9 17 31 63 127 511], 'XTickLabel', {'9','17','31','63','127','511'}, ...
        'XMinorTick', 'off', 'XMinorGrid', 'off', 'XLim', [9 511], 'YLim', [-37 -27]);
xlabel(ax, 'Receptive field (samples)'); ylabel(ax, 'NMSE (dB)');
add_legend(S, h, c(:,7), 'northeast');
save_pdf(f, S, 'fig2_rf.pdf');
end

% =====================================================================
function fig3(S, level)
% 1회째 측정의 출력 스펙트럼. 신경망은 약 10,000 MAC (MLP 9,920, TCN 9,793).
% Welch 방법: 8,192샘플, Blackman 창, 절반 겹침
sub = {'weblab_dpd_data', 'weblab_dpd_data2'}; name = {'fig3_psd.pdf', 'fig3_psd_level2.pdf'};
d = fullfile(S.here, 'TIME Remote User', sub{level});
if ~exist(d, 'dir'), d = fullfile(S.here, sub{level}); end
c = {'t_lin_r1',          S.GRAY,   '-',  0.9, 'Equalizer only'
     't_mp_r1',           [0 0 0],  ':',  1.1, 'MP-DPD'
     't_gmpX_r1',         S.ORANGE,  '--', 0.9, 'GMP-XL'
     't_mlp16_10k_s1_r1', S.RED,     '-',  0.9, 'MP-DPD+MLP'
     't_tcn30_10k_s1_r1', S.BLUE,   '-',  1.1, 'MP-DPD+TCN'};
FS = 983.04;                       % 표본화 주파수 (MHz)
L = 8192; EDGE = 104;              % 신호 대역의 끝 (MHz)
fr = (-L/2:L/2-1).' * FS / L;
k = (1:L).';                       % 대역 밖은 8칸(약 1 MHz)마다 한 점만 그려 점선이 또렷하게 보이게 한다
k = k(abs(fr) < EDGE + 4 | mod(k, 8) == 0);
k = k(abs(fr(k)) <= 201);
[f, ax] = new_figure(S, 'Fig. 3');
h = cell(1, size(c, 1));
for i = 1:size(c, 1)
    file = fullfile(d, [c{i,1} '.mat']);
    if ~exist(file, 'file'), error('파일이 없습니다: %s', file); end
    M = load(file, 'y');
    p = welch_psd(double(M.y(:)), L);
    p = p / mean(p(abs(fr) < EDGE));               % 신호 대역의 평균을 0 dB로
    q = 10*log10(smooth_psd(p, fr, EDGE));
    if i < size(c, 1), q(abs(fr) < EDGE) = NaN; end   % 대역 안은 곡선이 겹치므로 TCN만 그린다
    h{i} = plot(ax, fr(k), q(k), 'LineStyle', c{i,3}, 'Color', c{i,2}, 'LineWidth', c{i,4});
    b = @(f0) sum(p(abs(fr - f0) < 20));           % 표 II의 ACPR과 맞는지 확인
    fprintf('%-24s ACPR %.1f dB\n', c{i,5}, 10*log10(max(b(-126)/b(-84), b(126)/b(84))));
end
set(ax, 'XLim', [-200 200], 'XTick', -200:100:200, 'YLim', [-48 4], 'YTick', -40:10:0);
xlabel(ax, 'Frequency offset (MHz)'); ylabel(ax, 'Normalized PSD (dB)');
lg = add_legend(S, h, c(:,5), 'south');
set(lg, 'Units', 'normalized');
p = get(lg, 'Position'); a = get(ax, 'Position');
set(lg, 'Position', [a(1) + (a(3) - p(3))/2, a(2) + 0.06*a(4), p(3), p(4)]);
save_pdf(f, S, name{level});
end

function p = welch_psd(y, L)
w = 0.42 - 0.5*cos(2*pi*(0:L-1).'/(L-1)) + 0.08*cos(4*pi*(0:L-1).'/(L-1));   % Blackman 창
n = floor((numel(y) - L)/(L/2)) + 1; p = zeros(L, 1);
for i = 0:n-1
    p = p + abs(fft(y(i*L/2 + (1:L)) .* w)).^2;
end
p = fftshift(p) / n;
end

function s = smooth_psd(p, fr, edge)
% 이웃 주파수의 전력 평균. 대역 밖은 약 1.6 MHz(13칸), 대역 안은 약 0.6 MHz(5칸).
% 대역 끝의 급격한 변화가 번지지 않도록, 끝에 가까울수록 폭을 줄인다
df = fr(2) - fr(1); s = p; C = [0; cumsum(p)]; N = numel(p);
for i = 1:N
    m = 2 + 4*(abs(fr(i)) > edge);
    m = min(m, floor(abs(abs(fr(i)) - edge)/df));
    a = max(1, i - m); b = min(N, i + m);
    s(i) = (C(b+1) - C(a)) / (b - a + 1);
end
end

% =====================================================================
function [f, ax] = new_figure(S, name)
f = figure('Name', name, 'Color', 'w', 'Units', 'centimeters', 'Position', [3 3 S.WIDTH S.HEIGHT]);
set(f, 'PaperUnits', 'centimeters', 'PaperSize', [S.WIDTH S.HEIGHT], 'PaperPosition', [0 0 S.WIDTH S.HEIGHT]);
ax = axes('Parent', f, 'FontName', S.FONT, 'FontSize', S.SIZE, 'LineWidth', 0.5, 'Units', 'normalized', ...
          'Position', [0.13 0.155 0.825 0.81]);
hold(ax, 'on'); box(ax, 'on'); grid(ax, 'on');
set(ax, 'GridColor', [0.75 0.75 0.75], 'GridAlpha', 1, 'Layer', 'bottom');
end

function lg = add_legend(S, h, names, loc)
lg = legend([h{:}], names, 'Location', loc);
set(lg, 'FontName', S.FONT, 'FontSize', S.SIZE - 1, 'EdgeColor', 'w', 'Color', 'w');
end

function save_pdf(f, S, name)
out = fullfile(S.here, name);
if exist('exportgraphics', 'file') || exist('exportgraphics', 'builtin')
    exportgraphics(f, out, 'ContentType', 'vector', 'BackgroundColor', 'none');
else
    print(f, out, '-dpdf');
end
fprintf('저장: %s\n\n', out);
end

function T = read_csv(file)
% 첫 줄이 열 이름인 CSV를 문자열로 읽는다
if ~exist(file, 'file'), error('파일이 없습니다: %s', file); end
r = strsplit(strtrim(fileread(file)), {sprintf('\r\n'), sprintf('\n')});
n = strsplit(r{1}, ',');
for k = 1:numel(n), T.(n{k}) = cell(numel(r) - 1, 1); end
for i = 2:numel(r)
    v = strsplit(r{i}, ',', 'CollapseDelimiters', false);
    for k = 1:numel(n), T.(n{k}){i-1} = v{k}; end
end
end
