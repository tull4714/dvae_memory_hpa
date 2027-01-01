function weblab_dpd(mode, level)
% WEBLAB_DPD  실제 GaN PA에서 DPD를 만들고 평가한다 (T.I.M.E. WEB-LAB 4 ALL, UPC)
%
% 순서
%   1) weblab_dpd('ilc')    PA에 신호를 반복해서 보내며, 출력이 원하는 신호와 같아지는 입력을
%                           찾는다 (반복 학습 제어, ILC). 결과: weblab_dpd_data/train.mat
%   2) Colab에서 weblab_dpd_train.py 실행: 1)의 결과를 정답으로 여러 DPD를 학습하고,
%      학습에 쓰지 않은 시험 신호에 적용한 파형을 waves 폴더에 만든다.
%   3) weblab_dpd('test')   그 파형을 PA에 보내 EVM, ACPR, NMSE를 잰다.
%                           결과: weblab_dpd_data/dpd_results.csv
%   4) weblab_dpd('extra')  추가 비교: 은닉층 4개, 31샘플 창의 MLP를 TCN, 기존 MLP와 같은 회차에서 다시 잰다.
%                           먼저 Colab에서 weblab_dpd_extra_train.py를 실행하고 extra_waves.zip을 이 폴더에 푼다.
%                           결과: weblab_dpd_data/extra 폴더. 3)의 결과는 바꾸지 않는다.
% 모든 단계는 중단되면 같은 명령으로 이어서 할 수 있다.
%
% 출력 전력: weblab_dpd('ilc') 또는 weblab_dpd('ilc', 1)은 24.8 dBm (weblab_dpd_data 폴더),
%            weblab_dpd('ilc', 2)는 26.2 dBm (weblab_dpd_data2 폴더). 'test', 'extra'도 같다.
%
% 모든 DPD의 구조: 입력 -> [DPD 모델] -> s -> 공통 선형 등화기(FIR) -> 크기 제한 -> PA
%   등화기는 PA의 선형 응답(200 MHz 안에서 약 8 dB 기울기)을 보상하며 모든 DPD가 똑같이 쓴다.
%
% 준비: weblab_measure.m과 같은 폴더에 두고, weblab_measure('run')이 끝나 있어야 한다.

if nargin < 1, mode = 'ilc'; end
if nargin < 2, level = 1; end
if ischar(level) || isstring(level), level = str2double(level); end   % weblab_dpd ilc 2 형식도 허용
if ~any(level == [1 2]), error('두 번째 값은 1(24.8 dBm) 또는 2(26.2 dBm)입니다.'); end
% ------------------------------ 설정 ------------------------------
RMS = [0.085 0.100];          % 출력 단계 1, 2의 목표 출력 RMS (RX.yBB 단위)
C.TARGET_RMS = RMS(level);
C.ITER       = 7;             % ILC 측정 횟수
C.MU         = 0.8;           % ILC 갱신 비율 (200 MHz까지. 250 MHz에서 0으로 줄인다)
C.PROBE_DB   = -28;           % 응답을 재기 위해 더하는 작은 신호의 크기 (dB)
C.Z_MAX      = 1.0;           % PA 입력의 최대 진폭. 1을 넘기지 않는다
C.N_AVG      = 3;             % 서버의 평균 횟수 (최대 3)
REP = [2 1];                  % 시험에서 다항식 DPD의 반복 횟수 (신경망은 seed가 반복을 대신함)
C.REPEATS    = REP(level);
C.TIMEOUT    = 600;  C.PAUSE = 5;  C.FS = 983.04e6;  C.TX_BITS = 15;
C.TAPS       = 32;            % 등화기 길이: -32..32 (65탭)
% ------------------------------------------------------------------
here = fileparts(mfilename('fullpath'));
if isempty(here), here = pwd; end
addpath(genpath(here));
if ~any(exist('TX_RX_Remote_TIME_WebLAB') == [2 3 5 6 103]) %#ok<EXIST>
    error('이 파일을 TIME Remote User 폴더에 넣어 주세요.');
end
src = fullfile(here, 'weblab_data');
out = fullfile(here, 'weblab_dpd_data');
first = out;
if level == 2, out = fullfile(here, 'weblab_dpd_data2'); end
fprintf('출력 단계 %d: 목표 %.1f dBm, 폴더 %s\n', level, 46.17 + 20*log10(C.TARGET_RMS), out);
if ~exist(fullfile(out, 'waves'), 'dir'), mkdir(fullfile(out, 'waves')); end
if ~exist(fullfile(src, 'signal.mat'), 'file') || ~exist(fullfile(src, 'm_ofdm_p050_r1.mat'), 'file')
    error('weblab_data 폴더에 signal.mat과 m_ofdm_p050_r1.mat이 필요합니다.');
end
S = load(fullfile(src, 'signal.mat')); TX0 = S.TX0; PARAM = S.PARAM;
if level == 2 && ~exist(fullfile(out, 'testsig.mat'), 'file') && exist(fullfile(first, 'testsig.mat'), 'file')
    copyfile(fullfile(first, 'testsig.mat'), fullfile(out, 'testsig.mat'));   % 두 출력에서 같은 시험 신호를 쓴다
end
% LMBA 설정은 weblab_measure의 측정과 같은 값을 쓴다
S = load(fullfile(src, 'm_ofdm_p050_r1.mat'), 'C', 'x', 'y');
C.DELAY = S.C.DELAY; C.PHASE = S.C.PHASE; C.DPHASE = S.C.DPHASE;
fprintf('LMBA 설정: Delay %g, Phase %g, DPhase %g\n', C.DELAY, C.PHASE, C.DPHASE);

switch lower(mode)
    case 'ilc',  run_ilc(TX0, PARAM, C, out, S);
    case 'test', run_test(PARAM, C, out);
    case 'extra', run_extra(PARAM, C, out, level);
    otherwise,   error('mode는 ''ilc'', ''test'', ''extra'' 중 하나입니다.');
end
end

% =====================================================================
function run_ilc(TX0, PARAM, C, out, P0)
u = unit(TX0.uBB(:));
N = numel(u);
sigfile = fullfile(out, 'testsig.mat');
if ~exist(sigfile, 'file')                    % 시험 신호: 같은 규격의 새 신호
    [TX1, PARAM1] = new_signal(TX0, PARAM, u);
    T.TX1 = struct('uBB', TX1.uBB, 'symb_gBB', TX1.symb_gBB); T.PARAM1 = PARAM1;
    save_atomic(sigfile, T);
end
T = load(sigfile);
ut = unit(T.TX1.uBB(:));

f = fullfile(out, 'ilc.mat');
if exist(f, 'file')
    L = load(f);
    if L.C.TARGET_RMS ~= C.TARGET_RMS, error('TARGET_RMS가 달라졌습니다. ilc.mat을 지우고 다시 시작하세요.'); end
    if numel(L.nmse) < C.ITER, fprintf('ILC를 %d회째부터 이어서 합니다.\n', numel(L.nmse) + 1); end
else
    L.C = C;
    L.h = equalizer(P0.x, P0.y, C);
    L.s = C.TARGET_RMS * u;                   % 첫 입력: 등화기만 거친 신호
    L.nmse = []; L.nmse_in = []; L.acpr = []; L.pout = []; L.eff = []; L.clip = [];
    L.best = L.s; L.y1 = []; L.R = [];
end
yd = C.TARGET_RMS * u;
fr = freqs(N, C.FS);
mu = C.MU * min(max((250e6 - abs(fr)) / 50e6, 0), 1);
fprintf('\n%4s %10s %14s %10s %10s %8s %12s\n', '반복', 'NMSE(dB)', '대역 내(dB)', 'ACPR(dB)', '출력(dBm)', '효율(%)', '제한된 샘플');
for k = 1:numel(L.nmse), show(L, k); end
while numel(L.nmse) < C.ITER
    k = numel(L.nmse) + 1;
    if isempty(L.y1) || ~isempty(L.R)         % 보통의 측정
        [z, nc] = to_pa(L.s, L.h, C);
        [y, RX] = send_or_stop(z, PARAM, C);
        y = match(y, yd);                     % 지연과 위상만 맞춘다. 크기는 그대로 둔다
        if isempty(L.R), L.y1 = y; L.p1 = nc; L.RX1 = RX; save_atomic(f, L); pause(C.PAUSE); end
    end
    if isempty(L.R)
        % 첫 측정 뒤 한 번: 작은 시험 신호를 더해 보내고, 두 출력의 차이로 응답 R(f)를 잰다
        fprintf('     (PA의 주파수 응답을 재는 중)\n');
        [z, ~] = to_pa(L.s + probe(N, fr, C), L.h, C);
        [y2, ~] = send_or_stop(z, PARAM, C);
        L.R = response(probe(N, fr, C), match(y2, yd) - L.y1, fr);
        y = L.y1; nc = L.p1; RX = L.RX1;
    end
    first = isempty(L.nmse);
    e = yd - y;
    E = abs(fft(e)).^2; D = abs(fft(yd)).^2; in = abs(fr) < 105e6;
    L.nmse(k) = 10*log10(sum(E(abs(fr) < 200e6))/sum(D));
    L.nmse_in(k) = 10*log10(sum(E(in))/sum(D(in)));
    L.acpr(k) = max(acpr(y, C.FS));
    [L.pout(k), L.eff(k)] = power_of(RX);
    L.clip(k) = nc;
    if L.nmse(k) <= min(L.nmse), L.best = L.s; end
    if first
        % 잰 응답을 등화기에 합쳐, 이후에는 s의 오차가 곧 출력의 오차가 되게 한다 (대역 밖 포함)
        r = interp1(L.R.f, L.R.r, max(min(fr, 250e6), -250e6));
        t = min(max((abs(fr) - 250e6) / 100e6, 0), 1);
        r = r .* (1 - t) + t;                 % 350 MHz부터는 처음의 등화기 그대로
        c = zeros(N, 1); m = (-C.TAPS:C.TAPS).';
        c(mod(m, N) + 1) = L.h;
        c = ifft(fft(c) ./ r);
        L.h = c(mod(m, N) + 1) .* (0.5 + 0.5*cos(pi*m/(C.TAPS + 1))).^0.5;
        L.s = ifft(r .* fft(L.s));
    end
    L.s = L.s + ifft(mu .* fft(e));
    [z, nc] = to_pa(L.s, L.h, C);
    if nc > 0                                 % 제한에 걸린 샘플이 반복마다 계속 커지지 않게 한다
        c = zeros(N, 1); m = (-C.TAPS:C.TAPS).'; c(mod(m, N) + 1) = L.h;
        L.s = ifft(fft(z) ./ fft(c));
    end
    save_atomic(f, L);
    show(L, k);
    if numel(L.nmse) < C.ITER, pause(C.PAUSE); end
end
R.u = single(u); R.s = single(L.best); R.u_test = single(ut); R.h = L.h; R.target_rms = C.TARGET_RMS;
R.fs = C.FS; R.z_max = C.Z_MAX; R.nmse = L.nmse;
save_atomic(fullfile(out, 'train.mat'), R);
[~, k] = min(L.nmse);
fprintf('\n완료: %d회째 입력을 정답으로 저장했습니다 (|f| < 200 MHz의 NMSE %.2f dB).\n', k, L.nmse(k));
[~, d] = fileparts(out);
fprintf('다음: %s/train.mat을 Drive에 올리고 Colab에서 weblab_dpd_train.py를 실행하세요.\n', d);
end

function p = probe(N, fr, C)
% |f| < 300 MHz의 고정된 의사 난수 신호 (이어서 할 때도 같은 신호가 되도록 식으로 만든다)
n = (0:N-1).';
P = exp(2i*pi*mod(n*0.6180339887498949 + n.^2*7.548776662466927e-3, 1)) .* (abs(fr) < 300e6);
p = unit(ifft(P)) * C.TARGET_RMS * 10^(C.PROBE_DB/20);
end

function R = response(p, dy, fr)
% 5 MHz 간격의 복소 응답. 지나치게 작은 값은 갱신이 커지지 않도록 크기 0.3으로 제한한다
A = fft(p); B = fft(dy); R.f = (-300:5:300).' * 1e6; R.r = zeros(size(R.f));
for i = 1:numel(R.f)
    k = abs(fr - R.f(i)) < 4e6; R.r(i) = (A(k)'*B(k)) / (A(k)'*A(k));
end
R.r = R.r .* max(1, 0.3 ./ max(abs(R.r), 1e-6));
end

function [y, RX] = send_or_stop(z, PARAM, C)
try
    [y, RX] = send(z, PARAM, C);
catch err
    error('%s\n같은 명령을 다시 실행하면 이어서 합니다.', explain(err));
end
end

function [T, P] = new_signal(TX0, PARAM, u)
% 학습 신호와 독립인 시험 신호. 난수를 바꿔 WEB-LAB 함수로 만들고, 그래도 같은 신호가 나오면
% 같은 규격(부반송파, CP, 채널 배치)으로 직접 만든다.
N = numel(u);
indep = @(x) numel(x) == N && abs(unit(x(:))'*u)/N < 0.02;
rng(20261229, 'twister');
[T, P] = TIME_generate_signal(16, 40, [1 1 1 1 1]);
if indep(T.uBB), fprintf('시험 신호: WEB-LAB 함수로 새로 만들었습니다.\n'); return, end
P = PARAM; L = P.LTE;
m = double(L.res_fact); K = N/m; nf = double(L.fftSize); cp = double(L.cpLen); nu = double(L.numUsedSubcarriers);
ns = size(TX0.symb_gBB, 1)/nu; o = floor((nf - nu)/2);
lev = [-3 -1 1 3].'/sqrt(10);
rng(20261229, 'twister');
U = zeros(N, 1); T = struct(); T.symb_gBB = zeros(nu*ns, numel(L.Freq_loc));
fk = (-K/2:K/2-1).';
for i = 1:numel(L.Freq_loc)
    q = lev(randi(4, nu*ns, 1)) + 1i*lev(randi(4, nu*ns, 1));
    T.symb_gBB(:, i) = q;
    B = zeros(nf, ns); B(o+1:o+nu, :) = reshape(q, nu, ns);
    b = ifft(ifftshift(B, 1));
    b = [b(end-cp+1:end, :); b]; %#ok<AGROW>
    F = fftshift(fft(b(:)));
    F(abs(fk) * double(P.CLK.CLKBB)/N > 21e6) = 0;       % 채널 필터 (채널 간격 42 MHz)
    k = mod(fk + round(double(L.Freq_loc(i))/double(P.CLK.CLKBB)*N), N) + 1;
    U(k) = U(k) + F;
end
T.uBB = ifft(U); T.uBB = T.uBB / sqrt(mean(abs(T.uBB).^2)) * sqrt(mean(abs(TX0.uBB(:)).^2));
if ~indep(T.uBB), error('독립인 시험 신호를 만들지 못했습니다.'); end
fprintf('시험 신호: WEB-LAB 함수가 늘 같은 신호를 돌려주어, 같은 규격으로 직접 만들었습니다.\n');
end

function show(L, k)
fprintf('%4d %10.2f %14.2f %10.2f %10.2f %8.1f %12d\n', k, L.nmse(k), L.nmse_in(k), L.acpr(k), L.pout(k), L.eff(k), L.clip(k));
end

% =====================================================================
function run_test(PARAM, C, out)
R = load(fullfile(out, 'train.mat'));
T = load(fullfile(out, 'testsig.mat'));
u = unit(T.TX1.uBB(:)); yd = R.target_rms * u;
F = dir(fullfile(out, 'waves', 'w_*.mat'));
if isempty(F), error('%s 폴더에 Colab이 만든 w_*.mat 파일을 넣어 주세요.', fullfile(out, 'waves')); end
names = [{'lin'}, regexprep({F.name}, '^w_|\.mat$', '')];
% 한 바퀴씩 돌며 측정해, 시간에 따른 PA 변화가 특정 DPD에 몰리지 않게 한다
jobs = {}; isnet = ~cellfun(@isempty, regexp(names, '_s[1-9]\d*$'));
seed = zeros(size(names));
for i = find(isnet), t = regexp(names{i}, '_s(\d+)$', 'tokens'); seed(i) = str2double(t{1}{1}); end
for r = 1:max([C.REPEATS, seed])
    for i = 1:numel(names)
        if (isnet(i) && seed(i) == r) || (~isnet(i) && r <= C.REPEATS), jobs(end+1,:) = {names{i}, r}; end %#ok<AGROW>
    end
end
fprintf('측정 %d회 예정\n', size(jobs, 1));
fails = 0; rows = {};
for j = 1:size(jobs, 1)
    n = jobs{j,1}; r = jobs{j,2};
    f = fullfile(out, sprintf('t_%s_r%d.mat', n, r));
    if strcmp(n, 'lin'), s = yd; else
        W = load(fullfile(out, 'waves', ['w_' n '.mat'])); s = double(W.s(:));
    end
    if numel(s) ~= numel(u), error('%s의 길이가 시험 신호와 다릅니다.', n); end
    [z, nc] = to_pa(s, R.h, C);
    key = sum(abs(s)) + real(sum(s .* yd));   % 파형이 바뀌면 다시 측정하기 위한 값
    M = [];
    if exist(f, 'file'), M = load(f); if abs(M.key - key) > 1e-6*abs(key), M = []; end, end
    if isempty(M)
        fprintf('[%d/%d] %s (%d회째): 측정 중...\n', j, size(jobs,1), n, r);
        try
            [y, RX] = send(z, PARAM, C);
            M = struct('y', single(y), 'RX', RX, 'key', key, 'clip', nc, 'name', n);
            save_atomic(f, M); fails = 0;
        catch err
            fails = fails + 1; fprintf(2, '      실패: %s\n', explain(err));
            if fails >= 2, error('두 번 연속 실패해 멈춥니다. 같은 명령을 다시 실행하면 이어서 합니다.'); end
            continue
        end
        if j < size(jobs, 1), pause(C.PAUSE); end
    end
    q = metrics(double(M.y(:)), yd, T, C);
    [q.pout, q.eff] = power_of(M.RX);
    fprintf('[%d/%d] %-16s EVM %.3f %% (최악 채널 %.3f), ACPR %.2f dB, NMSE %.2f dB, %.2f dBm\n', ...
            j, size(jobs,1), n, q.evm, q.evm_worst, q.acpr, q.nmse, q.pout);
    rows(end+1,:) = {n, r, q.evm, q.evm_worst, q.acpr, q.nmse, q.nmse_in, q.pout, q.eff, q.gain_dB, M.clip}; %#ok<AGROW>
end
fid = fopen(fullfile(out, 'dpd_results.csv'), 'w');
fprintf(fid, 'model,repeat,evm_percent,evm_worst_percent,acpr_dB,nmse_dB,nmse_in_dB,pout_dBm,eff_percent,gain_error_dB,clipped\n');
for i = 1:size(rows, 1), fprintf(fid, '%s,%d,%.5f,%.5f,%.4f,%.4f,%.4f,%.3f,%.2f,%.4f,%d\n', rows{i,:}); end
fclose(fid);
if size(rows, 1) < size(jobs, 1), fprintf('일부 측정이 빠졌습니다. 같은 명령을 다시 실행하세요.\n'); end
fprintf('\n저장: %s\n', fullfile(out, 'dpd_results.csv'));
end

% =====================================================================
function run_extra(PARAM, C, out, level)
ROUNDS = 5;  MAX_GAP = 25;                    % 회차 수. 한 묶음의 측정이 이 시간(분) 안에 모두 끝나야 한다
R = load(fullfile(out, 'train.mat')); T = load(fullfile(out, 'testsig.mat'));
yd = R.target_rms * unit(T.TX1.uBB(:));
G = {{'mlp16_10k', 'mlp30d4_10k', 'tcn30_10k'}};              % 서로 비교할 묶음
if level == 2, G{2} = {'mlp16_3k', 'tcn30_3k'}; end
W = struct(); miss = {};
for g = 1:numel(G)
    for r = 1:ROUNDS
        for i = 1:numel(G{g})
            n = sprintf('%s_s%d', G{g}{i}, r); f = fullfile(out, 'waves', ['w_' n '.mat']);
            if exist(f, 'file'), W.(n) = f; else, miss{end+1} = n; end %#ok<AGROW>
        end
    end
end
if ~isempty(miss)
    error('%s 폴더에 다음 파형이 없습니다. extra_waves.zip을 이 폴더에 풀어 주세요.\n  %s', fullfile(out, 'waves'), strjoin(miss, ', '));
end
dst = fullfile(out, 'extra');
if ~exist(dst, 'dir'), mkdir(dst); end

% ---- 1) 지난 측정 뒤 달라진 선형 응답을 공통 등화기에 한 번 반영한다 (모든 DPD에 똑같이 적용)
f = fullfile(dst, 'equalizer.mat'); E = struct('h0', double(R.h(:)), 'err', []);
if exist(f, 'file'), E = load(f); end
yt = R.target_rms * unit(double(R.u(:))); s = double(R.s(:));
while numel(E.err) < 2
    k = numel(E.err) + 1;
    if k == 1, h = E.h0; else, h = E.h1; end
    fprintf('[준비 %d/2] ILC 입력으로 등화기 확인 중...\n', k);
    [y, ~] = send_or_stop(to_pa(s, h, C), PARAM, C);
    [e, c] = inband(match(y, yt), yt, C);
    if k == 1, E.h1 = correct(E.h0, c); end
    E.err(k) = e; save_atomic(f, E);
    pause(C.PAUSE);
end
h = E.h0; k = 1;
if E.err(2) < E.err(1), h = E.h1; k = 2; end
fprintf('ILC 입력의 대역 내 오차: 기존 등화기 %.2f dB, 갱신 %.2f dB -> %s 등화기 사용\n', E.err, ifelse(k));

% ---- 2) 회차마다 같은 묶음을 이어서 측정한다. 순서는 회차마다 바꾼다
total = ROUNDS * numel([G{:}]); fails = 0; cnt = 0; rows = {};
for r = 1:ROUNDS
    for g = 1:numel(G)
        n = numel(G{g}); ord = mod((0:n-1) + r - 1, n) + 1;
        done = false;
        while ~done
            D = cell(1, n); t = nan(1, n);
            for i = 1:n
                f = fullfile(dst, sprintf('x_%s_s%d.mat', G{g}{i}, r));
                if exist(f, 'file'), D{i} = load(f); t(i) = D{i}.time; end
            end
            ok = ~isnan(t);
            if all(ok) && (max(t) - min(t)) * 1440 <= MAX_GAP, break, end
            if any(ok) && (now - min(t(ok))) * 1440 > MAX_GAP - 4      %#ok<TNOW1>
                fprintf('     %d회차 묶음의 측정 간격이 길어져 이 묶음을 처음부터 다시 잽니다.\n', r);
                ok(:) = false;
            end
            i = ord(find(~ok(ord), 1));
            m = G{g}{i}; name = sprintf('%s_s%d', m, r);
            if ~any(ok)                       % 묶음을 새로 시작할 때는 남은 파일을 지운다
                for j = 1:n
                    f = fullfile(dst, sprintf('x_%s_s%d.mat', G{g}{j}, r)); if exist(f, 'file'), delete(f); end
                end
            end
            fprintf('[%d회차, 완료 %d/%d] %s 측정 중...\n', r, cnt + sum(ok), total, name);
            S = load(W.(name)); s = double(S.s(:));
            if numel(s) ~= numel(yd), error('%s의 길이가 시험 신호와 다릅니다.', name); end
            [z, nc] = to_pa(s, h, C);
            try
                [y, RX] = send(z, PARAM, C); fails = 0;
                save_atomic(fullfile(dst, ['x_' name '.mat']), struct('y', single(y), 'RX', RX, 'clip', nc, 'time', now, 'order', find(ord == i))); %#ok<TNOW1>
            catch err
                fails = fails + 1; fprintf(2, '      실패: %s\n', explain(err));
                if fails >= 3, error('세 번 연속 실패해 멈춥니다. 같은 명령을 다시 실행하면 이어서 합니다.'); end
            end
            pause(C.PAUSE);
        end
        for i = 1:n
            M = D{i}; q = metrics(double(M.y(:)), yd, T, C); [q.pout, q.eff] = power_of(M.RX);
            fprintf('  %d회차 %-12s EVM %.3f %% (최악 채널 %.3f), ACPR %.2f dB, NMSE %.2f dB, %.2f dBm\n', r, G{g}{i}, q.evm, q.evm_worst, q.acpr, q.nmse, q.pout);
            rows(end+1,:) = {G{g}{i}, r, M.order, datestr(M.time, 'yyyy-mm-dd HH:MM:SS'), q.evm, q.evm_worst, q.acpr, q.nmse, q.nmse_in, q.pout, q.eff, q.gain_dB, M.clip}; %#ok<AGROW,DATST>
        end
        cnt = cnt + n;
        write_extra(fullfile(dst, 'extra_results.csv'), rows);
    end
end

% ---- 3) 회차별 차이 (양수면 TCN이 좋음)
fprintf('\n같은 회차에서 TCN과의 차이 (평균, 괄호 안은 TCN이 좋은 회차 수)\n');
for g = 1:numel(G)
    for i = 1:numel(G{g}) - 1
        v = @(m, k) cell2mat(rows(strcmp(rows(:,1), m), k));
        a = v(G{g}{i}, 5) - v(G{g}{end}, 5); b = v(G{g}{i}, 7) - v(G{g}{end}, 7);
        fprintf('  %-12s - %-10s EVM %+.3f %%p (%d/%d), ACPR %+.2f dB (%d/%d)\n', G{g}{i}, G{g}{end}, mean(a), sum(a > 0), numel(a), mean(b), sum(b > 0), numel(b));
    end
end
fprintf('\n완료: %s\n', fullfile(dst, 'extra_results.csv'));
end

function t = ifelse(k)
t = {'기존', '갱신한'}; t = t{k};
end

function write_extra(f, rows)
fid = fopen(f, 'w');
fprintf(fid, 'model,round,order,time,evm_percent,evm_worst_percent,acpr_dB,nmse_dB,nmse_in_dB,pout_dBm,eff_percent,gain_error_dB,clipped\n');
for i = 1:size(rows, 1), fprintf(fid, '%s,%d,%d,%s,%.5f,%.5f,%.4f,%.4f,%.4f,%.3f,%.2f,%.4f,%d\n', rows{i,:}); end
fclose(fid);
end

function [e, r] = inband(y, yd, C)
% 대역 내 오차(dB)와, 출력에 남은 선형 응답 r(f) (5 MHz 간격 추정, 대역 밖에서는 1로 돌아간다)
N = numel(yd); fr = freqs(N, C.FS); X = fft(yd); Y = fft(y); in = abs(fr) < 105e6;
e = 10*log10(sum(abs(Y(in) - X(in)).^2) / sum(abs(X(in)).^2));
fc = (-100:5:100).' * 1e6; H = zeros(size(fc));
for i = 1:numel(fc), k = abs(fr - fc(i)) < 4e6; H(i) = (X(k)'*Y(k)) / (X(k)'*X(k)); end
r = interp1([-491.52e6; -150e6; fc; 150e6; 491.52e6], [1; 1; H; 1; 1], fr, 'linear', 1);
end

function h = correct(h, r)
% 등화기를 r로 나눈다
N = numel(r); T = (numel(h) - 1)/2; k = mod((-T:T).', N) + 1;
c = zeros(N, 1); c(k) = h; c = ifft(fft(c) ./ r); h = c(k);
end

function q = metrics(y, yd, T, C)
N = numel(yd); fr = freqs(N, C.FS); in = abs(fr) < 105e6;
y = match(y, yd);
q.gain_dB = 20*log10(norm(y)/norm(yd));
g = (yd'*y)/(yd'*yd); e = y/g - yd;
E = abs(fft(e)).^2; D = abs(fft(yd)).^2;
q.nmse = 10*log10(sum(E)/sum(D)); q.nmse_in = 10*log10(sum(E(in))/sum(D(in)));
q.acpr = max(acpr(y, C.FS));
v = evm(y, T.TX1.symb_gBB, T.PARAM1);
q.evm = sqrt(mean(v.^2)); q.evm_worst = max(v);
end

function v = evm(y, symb, P)
% 채널별 OFDM 복조 후의 RMS EVM (%). 채널마다 복소 이득 하나만 맞추고, 부반송파별 등화는 하지 않는다
L = P.LTE; N = numel(y); m = double(L.res_fact); K = N/m; nf = double(L.fftSize); cp = double(L.cpLen); nu = double(L.numUsedSubcarriers);
Y = fft(y); v = zeros(1, numel(L.Freq_loc));
for i = 1:numel(v)
    sh = round(double(L.Freq_loc(i)) / double(P.CLK.CLKBB) * N);
    k = mod((-K/2:K/2-1).' + sh, N) + 1;      % 채널을 중심으로 옮기고 1/16로 줄인다
    b = ifft(ifftshift(Y(k)));
    b = reshape(b, nf + cp, []); b = b(cp+1:end, :);
    B = fftshift(fft(b), 1);
    o = floor((nf - nu)/2);
    r = reshape(B(o+1:o+nu, :), [], 1); t = double(symb(:, i));
    g = (t'*r)/(t'*t);
    v(i) = 100 * norm(r/g - t) / norm(t);
end
end

function a = acpr(y, fs)
% 양 끝 채널(+-84 MHz)의 바로 옆 40 MHz 대역(+-126 MHz) 전력 / 끝 채널 전력
Y = abs(fft(y)).^2; fr = freqs(numel(y), fs);
b = @(c) sum(Y(abs(fr - c) < 20e6));
a = 10*log10([b(-126e6)/b(-84e6), b(126e6)/b(84e6)]);
end

% =====================================================================
function h = equalizer(x, y, C)
% 작은 신호의 측정값으로 PA 선형 응답의 역(FIR)을 만든다
x = double(x(:)); y = match(double(y(:)), x); N = numel(x); fr = freqs(N, C.FS);
X = fft(x); Y = fft(y); fc = (-102:3:102).' * 1e6; H = zeros(size(fc));
for i = 1:numel(fc)
    k = abs(fr - fc(i)) < 2.5e6; H(i) = (X(k)'*Y(k)) / (X(k)'*X(k));
end
G = 1 ./ H;
gm = mean(abs(G));                            % 대역 밖은 끝값을 유지하다가 평균 크기로 이어 준다
f = [-491.52e6; -300e6; -180e6; fc; 180e6; 300e6; 491.52e6];
g = [gm; gm; G(1); G; G(end); gm; gm];
Q = interp1(f, g, fr, 'linear', gm);
t = ifft(Q); k = (-C.TAPS:C.TAPS).';
win = 0.5 + 0.5*cos(pi*k/(C.TAPS + 1));
h = t(mod(k, N) + 1) .* win;
end

function [z, nc] = to_pa(s, h, C)
% 공통 등화기와 크기 제한
N = numel(s); c = zeros(N, 1); T = (numel(h) - 1)/2;
c(mod((-T:T).', N) + 1) = h;
z = ifft(fft(double(s(:))) .* fft(c));
a = abs(z); nc = sum(a > C.Z_MAX);
z = z .* min(1, C.Z_MAX ./ max(a, eps));
end

function y = match(y, x)
% y의 지연과 위상을 x에 맞춘다. 크기는 바꾸지 않는다
N = numel(x); if numel(y) ~= N, error('출력 길이(%d)가 입력(%d)과 다릅니다.', numel(y), N); end
X = fft(x); c = ifft(fft(y) .* conj(X));
[~, i] = max(abs(c)); y = circshift(y, -(i-1));
Y = fft(y); P = Y .* conj(X); k = ifftshift((0:N-1).' - floor(N/2));
d = fminbnd(@(d) -abs(sum(P .* exp(1i*2*pi*k*d/N))), -1, 1, optimset('TolX', 1e-5));
y = ifft(Y .* exp(1i*2*pi*k*d/N));
y = y * exp(-1i*angle(x'*y));
end

function f = freqs(N, fs)
f = (0:N-1).'; f(f >= N/2) = f(f >= N/2) - N; f = f*fs/N;
end

function u = unit(x)
u = x / sqrt(mean(abs(x).^2));
end

function [p, e] = power_of(RX)
p = NaN; e = NaN;
if isfield(RX, 'RFpower')
    if isfield(RX.RFpower, 'meanpower_dBm'), p = double(RX.RFpower.meanpower_dBm(1)); end
    if isfield(RX.RFpower, 'Eff'), e = double(RX.RFpower.Eff(1)); end
end
end

function [y, RX] = send(z, PARAM, C)
q = 2^C.TX_BITS; z = round(z*q)/q;
TX.uBB = z; TX.xBB = z;
[b, c] = LMBA_shaping_function(z, PARAM, C.DELAY, C.PHASE, C.DPHASE);
TX.xBB_Bal = round(b*q)/q; TX.xBB_CSP = round(c*q)/q;
MISC.n_AVG = C.N_AVG; MISC.SigAlignment = 1;
before = tx_files();
cleaner = onCleanup(@() remove_new(before));
RX = TX_RX_Remote_TIME_WebLAB(TX, MISC, C.TIMEOUT);
if ~isfield(RX, 'yBB') || isempty(RX.yBB), error('서버가 출력 파형을 돌려주지 않았습니다.'); end
y = double(RX.yBB(:)); RX = rmfield(RX, 'yBB');
end

function s = tx_files()
d = dir('TX_*.mat'); s = {d.name};
end

function remove_new(before)
f = setdiff(tx_files(), before);
for i = 1:numel(f)
    if ~isempty(regexp(f{i}, '^TX_\d{4}_\d{6}_\d+\.mat$', 'once')), delete(f{i}); end
end
end

function m = explain(err)
m = err.message;
if ~isempty(strfind(m, 'files_ftp')) %#ok<STREMP>
    m = '제한 시간 안에 서버 응답을 받지 못했습니다. 잠시 뒤 다시 실행하세요.';
end
end

function save_atomic(f, M)
t = [f '.tmp']; save(t, '-struct', 'M', '-v7'); movefile(t, f, 'f');
end
