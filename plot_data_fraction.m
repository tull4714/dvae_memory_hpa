% plot_data_fraction.m
% 데이터 비율 곡선: 학습 데이터 비율에 따른 노이즈 없는 EVM (5회 학습 평균 ± 표준편차)
% 입력: collect_repeat.py가 만든 summary_repeat.csv (vt-ae 폴더에서 복사해 이 파일과 같은 폴더에 둠)
% 출력: data_fraction.pdf, data_fraction.png
% 실행: 이 파일이 있는 폴더에서 plot_data_fraction

clear; close all;

%% ===================== 설정 =====================
CSV   = 'summary_repeat.csv';
BATCH = 512;                                      % 실험 2의 배치 (같은 배치의 조건만 그림)
N_SYM_TOTAL = 100000;                             % 전체 학습 신호의 OFDM 심볼 수 (x축 보조 표시용)
G_DEFAULT = 1.0;                                  % 기본 목표 이득 (5차 PA)

%% ===================== 데이터 =====================
T = readtable(CSV);
T = T(T.batch == BATCH, :);
if ismember('pa_model', T.Properties.VariableNames)   % 메모리 다항식 PA 결과만 (Wiener–Hammerstein 'wh' 제외)
    T = T(strcmp(T.pa_model, 'mp'), :);
end
if ismember('g_target', T.Properties.VariableNames)  % 실험 3(목표 이득 변경) 결과는 제외
    T = T(abs(T.g_target - G_DEFAULT) < 1e-9, :);
end
models = {'transformer_conv', 'vtae'};
names  = {'Transformer DPD', 'VT-AE DPD (proposed)'};
colors = {[0.165 0.471 0.839], [0.922 0.408 0.204]};
lstyle = {'-.', '-'};
marker = {'^', 'o'};
filled = [false, true];

W = 3.45; H = 2.5; FS = 8; gridc = [0.85 0.85 0.83];

%% ===================== 그림 =====================
f = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 W H]);
set(f, 'PaperUnits', 'inches', 'PaperSize', [W H], 'PaperPosition', [0 0 W H]);
hold on;
for i = 1:numel(models)
    R = T(strcmp(T.model, models{i}), :);
    R = sortrows(R, 'fraction');
    x = 100 * R.fraction;                         % 데이터 비율 [%]
    y = R.evm_mean;
    e = R.evm_std;
    e(isnan(e)) = 0;
    if filled(i), mfc = colors{i}; else, mfc = 'w'; end
    h = errorbar(x, y, e);
    set(h, 'Color', colors{i}, 'LineStyle', lstyle{i}, 'LineWidth', 1.2, ...
        'Marker', marker{i}, 'MarkerSize', 4, 'MarkerFaceColor', mfc, ...
        'CapSize', 4, 'DisplayName', names{i});
    fprintf('%s\n', names{i});
    for k = 1:height(R)
        fprintf('  데이터 %6.2f %% (%6d 심볼): EVM %.3f ± %.3f %% (n = %d)\n', ...
                x(k), round(R.fraction(k) * N_SYM_TOTAL), y(k), e(k), R.n(k));
    end
end
hold off;

set(gca, 'XScale', 'log', 'XTick', [1 2 5 10 20 50 100], ...
    'XTickLabel', {'1', '2', '5', '10', '20', '50', '100'}, 'XLim', [0.8 125]);
xlabel('Training data (% of 100,000 OFDM symbols)');
ylabel('Noise-free EVM (%)');
lg = legend('Location', 'northeast'); set(lg, 'Box', 'off', 'FontSize', FS - 1);
set(gca, 'FontName', 'Times', 'FontSize', FS, 'Box', 'off', 'LineWidth', 0.6, ...
    'XColor', [0.32 0.32 0.31], 'YColor', [0.32 0.32 0.31], ...
    'XGrid', 'on', 'YGrid', 'on', 'GridColor', gridc, 'GridAlpha', 1, 'Layer', 'bottom');

%% ===================== 저장 =====================
if exist('exportgraphics', 'file')                % MATLAB R2020a 이상
    exportgraphics(f, 'data_fraction.pdf', 'ContentType', 'vector');
    exportgraphics(f, 'data_fraction.png', 'Resolution', 300);
else
    print(f, 'data_fraction', '-dpdf');
    print(f, 'data_fraction', '-dpng', '-r300');
end
disp('저장 완료: data_fraction.pdf, data_fraction.png');
