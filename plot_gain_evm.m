% plot_gain_evm.m
% 같은 출력 이득에서 비교: 출력 이득 |g| 대 노이즈 없는 EVM (실험 3)
%   점 = 각 학습, 큰 마커 = 목표 이득 G별 평균, 선 = 모델별 직선 맞춤 (EVM = a + b·|g|)
% 입력: collect_repeat.py가 만든 all_runs.csv (vt-ae 폴더에서 복사해 이 파일과 같은 폴더에 둠)
% 출력: gain_evm_f<데이터 비율>.pdf / .png  (데이터 비율마다 한 장)
% 실행: 이 파일이 있는 폴더에서 plot_gain_evm

clear; close all;

%% ===================== 설정 =====================
CSV       = 'all_runs.csv';
BATCH     = 512;
FRACTIONS = [0.01, 0.02, 0.05];                   % 그릴 데이터 비율 (실험 3 조건)

models = {'transformer_conv', 'vtae'};
names  = {'Transformer DPD', 'VT-AE DPD (proposed)'};
colors = {[0.165 0.471 0.839], [0.922 0.408 0.204]};
lstyle = {'-.', '-'};
marker = {'^', 'o'};
filled = [false, true];
W = 3.45; H = 2.5; FS = 8; gridc = [0.85 0.85 0.83];

T = readtable(CSV);
T = T(T.batch == BATCH, :);
if ismember('pa_model', T.Properties.VariableNames)   % 메모리 다항식 PA 결과만 (Wiener–Hammerstein 'wh' 제외)
    T = T(strcmp(T.pa_model, 'mp'), :);
end

for fr = FRACTIONS
    R0 = T(abs(T.fraction - fr) < 1e-9, :);
    if isempty(R0), fprintf('데이터 %g: 결과 없음\n', fr); continue; end

    f = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 W H]);
    set(f, 'PaperUnits', 'inches', 'PaperSize', [W H], 'PaperPosition', [0 0 W H]);
    hold on;
    hl = gobjects(1, numel(models));
    fprintf('\n데이터 %g %%\n', 100 * fr);
    for i = 1:numel(models)
        R = R0(strcmp(R0.model, models{i}), :);
        if isempty(R), continue; end
        if filled(i), mfc = colors{i}; else, mfc = 'w'; end
        % 각 학습 (작은 점)
        plot(R.gain, R.evm, marker{i}, 'MarkerSize', 3, 'Color', colors{i}, ...
             'MarkerFaceColor', 'none', 'LineWidth', 0.5, 'HandleVisibility', 'off');
        % 목표 이득별 평균 (큰 마커)
        G = unique(R.g_target);
        mg = zeros(size(G)); me = zeros(size(G));
        for k = 1:numel(G)
            S = R(abs(R.g_target - G(k)) < 1e-9, :);
            mg(k) = mean(S.gain); me(k) = mean(S.evm);
            fprintf('  %-22s G = %.2f: 출력 이득 %.4f, EVM %.3f %% (n = %d)\n', names{i}, G(k), mg(k), me(k), height(S));
        end
        plot(mg, me, marker{i}, 'MarkerSize', 5, 'Color', colors{i}, 'MarkerFaceColor', mfc, ...
             'LineWidth', 1, 'HandleVisibility', 'off');
        % 직선 맞춤 (목표 이득이 2개 이상일 때만. 하나뿐이면 학습 편차만 남아 기울기가 의미 없음)
        if numel(G) >= 2
            p = polyfit(R.gain, R.evm, 1);
            xg = linspace(min(R.gain), max(R.gain), 50);
            hl(i) = plot(xg, polyval(p, xg), 'Color', colors{i}, 'LineStyle', lstyle{i}, 'LineWidth', 1.2, ...
                         'DisplayName', names{i});
            fprintf('  %-22s 직선: EVM = %.3f + %.3f x |g|  (이득 0.01당 %.3f %%p)\n', names{i}, p(2), p(1), p(1) / 100);
        else
            hl(i) = plot(mg, me, marker{i}, 'MarkerSize', 5, 'Color', colors{i}, 'MarkerFaceColor', mfc, ...
                         'LineStyle', 'none', 'DisplayName', names{i});
            fprintf('  %-22s 목표 이득이 1개뿐 (G = %.2f) → 직선 맞춤 생략. 실험 3이 끝났는지 확인\n', names{i}, G(1));
        end
    end
    hold off;
    xlabel('Output gain |{\it g}|');
    ylabel('Noise-free EVM (%)');
    title(sprintf('%g%% training data', 100 * fr), 'FontWeight', 'normal', 'FontSize', FS);
    lg = legend(hl(isgraphics(hl)), 'Location', 'northwest'); set(lg, 'Box', 'off', 'FontSize', FS - 1);
    set(gca, 'FontName', 'Times', 'FontSize', FS, 'Box', 'off', 'LineWidth', 0.6, ...
        'XColor', [0.32 0.32 0.31], 'YColor', [0.32 0.32 0.31], ...
        'XGrid', 'on', 'YGrid', 'on', 'GridColor', gridc, 'GridAlpha', 1, 'Layer', 'bottom');

    name = sprintf('gain_evm_f%g', fr);
    if exist('exportgraphics', 'file')
        exportgraphics(f, [name '.pdf'], 'ContentType', 'vector');
        exportgraphics(f, [name '.png'], 'Resolution', 300);
    else
        print(f, name, '-dpdf');
        print(f, name, '-dpng', '-r300');
    end
    fprintf('  저장: %s.pdf, %s.png\n', name, name);
end
