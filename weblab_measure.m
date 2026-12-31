function weblab_measure(mode)
% WEBLAB_MEASURE  T.I.M.E. WEB-LAB 4 ALL(UPC)의 실제 GaN PA를 DPD 없이 측정한다.
%
% 목적: 실측 PA에 긴 포락선 메모리(트랩)가 있는지 확인할 입출력 데이터를 얻는다.
%
% 준비
%   1) https://csc.upc.edu/en/t-i-m-e-weblab4all/system-and-scoring-details 에서
%      "TIME Remote User.zip"을 받아 이 파일이 있는 폴더에 압축을 푼다.
%   2) MATLAB R2021b 이상에서 이 파일이 있는 폴더로 이동한다.
%
% 사용
%   weblab_measure('check')   1회만 측정해 동작을 확인
%   weblab_measure('tune')    LMBA 두 입력의 위상을 8점 훑어 출력 전력이 가장 큰 값을 저장
%   weblab_measure('run')     본 측정 8회 (tune에서 찾은 위상 사용). 중단되면 다시 실행해 이어서 측정
%   weblab_measure('delay')   측정 5회. 주파수별 응답으로 두 입력의 지연과 위상을 함께 맞춘다
%   weblab_measure('run2')    delay에서 찾은 설정으로 본 측정 4회 (weblab_data2 폴더에 따로 저장)
%
% 결과: weblab_data 폴더의 signal.mat, m_*.mat, summary.csv

if nargin < 1, mode = 'check'; end

% ------------------------------ 설정 ------------------------------
C.MODULATION = 16;            % 16-QAM (논문과 같음)
C.CHANNEL_BW = 40;            % MHz. 5채널이면 200 MHz, 오버샘플링 약 4.9배
C.CONFIG     = [1 1 1 1 1];   % 채널 5개 모두 사용
C.FS         = 983.04e6;      % 표본화 주파수 (WEB-LAB 안내 페이지의 값)
C.PEAKS      = [0.5 0.75 1.0];% PA 입력의 최대 진폭. 1을 넘기지 않는다
C.BURST_LOW  = 0.3;           % 버스트 신호의 낮은 구간 진폭 비율
C.REPEATS    = 2;             % 같은 신호의 반복 횟수 (측정 잡음 확인용)
C.N_AVG      = 1;             % 서버의 평균 횟수 1~3
C.TIMEOUT    = 600;           % 최대 대기 시간(초). 업로드에 걸리는 시간도 포함된다
C.TX_BITS    = 15;            % 보내는 파형의 양자화(부호 제외 비트). 업로드 크기를 약 1/3로 줄인다
C.PAUSE      = 5;             % 측정 사이의 간격(초). 공용 장비이므로 0으로 두지 않는다
C.DELAY  = [];                % LMBA 두 입력의 지연(샘플).  []이면 예제 파일에서 찾고,
C.PHASE  = [];                % 중심 주파수의 위상(도).      []이면 tune 결과를 먼저 쓴다
C.DPHASE = [];                % +100 MHz에서의 위상(도)
% ------------------------------------------------------------------

here = fileparts(mfilename('fullpath'));
if isempty(here), here = pwd; end
addpath(genpath(here));
need = {'TIME_generate_signal', 'LMBA_shaping_function', 'TX_RX_Remote_TIME_WebLAB'};
for i = 1:numel(need)
    if ~any(exist(need{i}) == [2 3 5 6 103]) %#ok<EXIST>
        error('%s 함수가 없습니다. TIME Remote User.zip의 압축을 이 폴더에 풀어 주세요: %s', need{i}, here);
    end
end
if any(C.PEAKS > 1), error('PEAKS는 1을 넘길 수 없습니다.'); end
out = fullfile(here, 'weblab_data');
if ~exist(out, 'dir'), mkdir(out); end
tunefile = fullfile(out, 'tuned.mat');
delayfile = fullfile(out, 'tuned_delay.mat');
if strcmpi(mode, 'run2')
    if ~exist(delayfile, 'file'), error('먼저 weblab_measure(''delay'')를 실행해 주세요.'); end
    S = load(delayfile); C.DELAY = S.delay; C.PHASE = S.phase; C.DPHASE = 0;
elseif strcmpi(mode, 'delay')
    C.DELAY = 0; C.PHASE = 0; C.DPHASE = 0;
end
if isempty(C.PHASE) && exist(tunefile, 'file') && ~strcmpi(mode, 'tune')
    S = load(tunefile); C.PHASE = S.phase;
    fprintf('tune에서 찾은 위상 %.1f도를 씁니다.\n', C.PHASE);
elseif strcmpi(mode, 'run') && isempty(C.PHASE)
    fprintf('주의: tune을 하지 않아 예제 파일의 위상을 씁니다. 먼저 weblab_measure(''tune'')을 권합니다.\n');
end
C = find_shaping(C);

% 신호는 한 번만 만들어 저장하고, 모든 측정에 같은 신호를 쓴다
sigfile = fullfile(out, 'signal.mat');
if exist(sigfile, 'file')
    S = load(sigfile); TX0 = S.TX0; PARAM = S.PARAM;
else
    [TX0, PARAM] = TIME_generate_signal(C.MODULATION, C.CHANNEL_BW, C.CONFIG);
    save(sigfile, 'TX0', 'PARAM', 'C', '-v7');
end
u = TX0.uBB / max(abs(TX0.uBB(:)));          % 최대 진폭 1
N = numel(u);
fprintf('신호: %d샘플, %.1f us, PAPR %.2f dB\n', N, N/C.FS*1e6, ...
        -10*log10(mean(abs(u(:)).^2)));
fprintf('LMBA 설정: Delay %g, Phase %g, DPhase %g\n', C.DELAY, C.PHASE, C.DPHASE);

switch lower(mode)
    case 'delay'
        tune_delay(u * 0.75, TX0, PARAM, C, out, delayfile);
        return
    case 'run2'                               % 1단계 비교에 쓰는 신호만 다시 측정
        out = fullfile(here, 'weblab_data2');
        if ~exist(out, 'dir'), mkdir(out); end
        jobs = {};
        for r = 1:C.REPEATS
            for p = [0.5 1.0]
                jobs(end+1, :) = {sprintf('ofdm_p%03d', round(100*p)), u*p, r}; %#ok<AGROW>
            end
        end
    case 'check'
        jobs = {'check', u * C.PEAKS(1), 1};
    case 'tune'
        tune(u * 0.75, TX0, PARAM, C, tunefile);
        return
    case 'run'
        jobs = {};
        for r = 1:C.REPEATS                   % 반복은 시간 간격을 두고 측정한다
            for p = C.PEAKS
                jobs(end+1, :) = {sprintf('ofdm_p%03d', round(100*p)), u*p, r}; %#ok<AGROW>
            end
            jobs(end+1, :) = {'burst', u .* burst_env(size(u), C.BURST_LOW), r}; %#ok<AGROW>
        end
    otherwise
        error('mode는 ''check'', ''tune'', ''run'', ''delay'', ''run2'' 중 하나입니다.');
end

fails = 0;
for k = 1:size(jobs, 1)
    name = sprintf('m_%s_r%d', jobs{k,1}, jobs{k,3});
    f = fullfile(out, [name '.mat']);
    if exist(f, 'file') && ~strcmpi(mode, 'check') && same_setting(f, C)
        fprintf('[%d/%d] %s: 이미 있음, 건너뜀\n', k, size(jobs,1), name);
        continue
    end
    fprintf('[%d/%d] %s: 측정 중...\n', k, size(jobs,1), name);
    try
        M = measure(jobs{k,2}, TX0, PARAM, C);
        M.name = name; M.time = datestr(now, 31); %#ok<TNOW1,DATST>
        save_atomic(f, M);
        fails = 0;
        fprintf('      출력 %s (%d샘플), 평균 출력 %.2f dBm, 효율 %.1f%%, 선형 이득 기준 NMSE %.2f dB\n', ...
                M.y_field, numel(M.y), M.pout_dBm, M.eff, M.nmse_linear_dB);
    catch err
        fails = fails + 1;
        fprintf(2, '      실패: %s\n', explain(err));
        if fails >= 2
            error('두 번 연속 실패해 멈춥니다. 잠시 뒤 같은 명령을 다시 실행하면 이어서 측정합니다.');
        end
    end
    if k < size(jobs, 1), pause(C.PAUSE); end
end
summarize(out, C);
end

% =====================================================================
function M = measure(x, TX0, PARAM, C)
% 신호 x를 보내고 PA 출력을 받는다
q = 2^C.TX_BITS;
x = round(x*q)/q;
TX = TX0;
TX.uBB = x;  TX.xBB = x;
[bal, csp] = LMBA_shaping_function(x, PARAM, C.DELAY, C.PHASE, C.DPHASE);
TX.xBB_Bal = round(bal*q)/q;  TX.xBB_CSP = round(csp*q)/q;
pk = max([max(abs(TX.xBB_Bal(:))), max(abs(TX.xBB_CSP(:)))]);
if pk > 1.001
    fprintf('      참고: 분배 후 최대 진폭이 %.3f로 1을 넘습니다 (PA 입력이 잘릴 수 있음)\n', pk);
end
MISC.n_AVG = C.N_AVG;
MISC.SigAlignment = 1;
before = tx_files();
cleaner = onCleanup(@() remove_new(before));   % WEB-LAB 함수가 남긴 임시 업로드 파일을 지운다
RX = TX_RX_Remote_TIME_WebLAB(TX, MISC, C.TIMEOUT);
if isempty(RX), error('서버가 빈 결과를 돌려주었습니다.'); end
if isfield(RX, 'yBB') && ~isempty(RX.yBB)
    y = RX.yBB(:); M.y_field = 'RX.yBB'; RX = rmfield(RX, 'yBB');
else
    [y, M.y_field] = find_output(RX, {x, TX.xBB_Bal, TX.xBB_CSP});
end
M.x = single(x(:)); M.y = single(y(:));        % 파일 크기를 줄이려고 단정밀도로 저장
M.RX = RX;  M.C = C;  M.fs = C.FS;
M.pout_dBm = NaN; M.eff = NaN;
if isfield(RX, 'RFpower')
    if isfield(RX.RFpower, 'meanpower_dBm'), M.pout_dBm = double(RX.RFpower.meanpower_dBm(1)); end
    if isfield(RX.RFpower, 'Eff'), M.eff = double(RX.RFpower.Eff(1)); end
end
M.nmse_linear_dB = NaN;
if isempty(y)
    M.y_field = '(찾지 못함: RX 전체를 저장했음)';
else
    M.nmse_linear_dB = nmse_gain(align_to(y, x), x(:));
end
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

function tf = same_setting(f, C)
% LMBA 설정이 다른 예전 측정은 다시 측정한다
S = load(f, 'C');
tf = isequal([S.C.DELAY S.C.PHASE S.C.DPHASE], [C.DELAY C.PHASE C.DPHASE]);
end

function m = explain(err)
m = err.message;
if ~isempty(strfind(m, 'files_ftp')) %#ok<STREMP>
    m = '제한 시간 안에 서버 응답을 받지 못했습니다. 설정의 C.TIMEOUT을 늘리거나 잠시 뒤 다시 실행하세요.';
end
end

function [y, field] = find_output(RX, sent)
% RX의 필드 이름이 공개되어 있지 않으므로, 입력과 상관이 가장 큰 복소 파형을 출력으로 고른다.
% 보낸 신호의 사본은 제외한다.
y = []; field = ''; best = 0.3;               % 상관 0.3 미만이면 출력으로 보지 않음
L = collect(RX, 'RX', {});
x = sent{1}(:);
for i = 1:size(L, 1)
    v = double(L{i,2}(:));
    if numel(v) < numel(x)/2 || isreal(v) || ~any(v) || any(~isfinite(v)), continue, end
    copy = false;
    for j = 1:numel(sent)
        s = sent{j}(:);
        if numel(s) == numel(v) && nmse_gain(v, s) < -80, copy = true; end
    end
    if copy, continue, end
    c = xc(v, x);
    r = max(abs(c)) / (norm(v) * norm(x));
    if r > best, best = r; y = v; field = L{i,1}; end
end
end

function L = collect(s, path, L)
% 구조체와 셀 안의 숫자 배열을 모두 모은다. 행렬은 채널(열)별로 나눈다
if isstruct(s)
    f = fieldnames(s);
    for e = 1:numel(s)
        for i = 1:numel(f), L = collect(s(e).(f{i}), [path '.' f{i}], L); end
    end
elseif iscell(s)
    for i = 1:numel(s), L = collect(s{i}, sprintf('%s{%d}', path, i), L); end
elseif isnumeric(s) && ~isempty(s)
    if isvector(s)
        L(end+1, :) = {path, s};
    elseif ndims(s) == 2 %#ok<ISMAT>
        if size(s,1) < size(s,2), s = s.'; end
        if size(s,2) <= 8
            for i = 1:size(s,2), L(end+1, :) = {sprintf('%s(:,%d)', path, i), s(:,i)}; end %#ok<AGROW>
        end
    end
end
end

function c = xc(y, x)
% 원형 상호 상관. 길이는 긴 쪽에 맞춘다
n = max(numel(y), numel(x));
c = ifft(fft(y(:), n) .* conj(fft(x(:), n)));
end

function a = align_to(y, x)
% 정수와 소수 지연을 맞춘 뒤 x와 같은 길이로 자른다
x = double(x(:)); y = double(y(:)); N = numel(x);
[~, i] = max(abs(xc(y, x)));
y = circshift(y, -(i-1));
if numel(y) < N, y(N) = 0; end
a = y(1:N);
A = fft(a);
P = A .* conj(fft(x));
k = ifftshift((0:N-1).' - floor(N/2));
d = fminbnd(@(d) -abs(sum(P .* exp(1i*2*pi*k*d/N))), -1, 1, optimset('TolX', 1e-5));  % 소수 지연(샘플)
a = ifft(A .* exp(1i*2*pi*k*d/N));
end

function e = nmse_gain(y, x)
% 복소 이득 하나를 맞춘 뒤의 NMSE (dB)
y = y(:); x = x(:);
g = (x' * y) / (x' * x);
e = 10*log10(sum(abs(y - g*x).^2) / sum(abs(g*x).^2) + 1e-20);
end

function w = burst_env(sz, low)
% 앞 50%는 낮게, 다음 25%는 최대로, 마지막 25%는 다시 낮게. 경계는 256샘플 동안 부드럽게 바꾼다
N = prod(sz); w = low * ones(N, 1);
a = round(N/2); b = round(3*N/4); r = 256;
w(a+1:b) = 1;
c = (1 - cos(pi*(1:r).'/(r+1))) / 2;
w(a+1:a+r)   = low + (1-low)*c;
w(b-r+1:b)   = low + (1-low)*flipud(c);
w = reshape(w, sz);
end

function C = find_shaping(C)
% 지정하지 않은 LMBA 값을 WEB-LAB 예제 파일에서 찾는다
key = {'DELAY','PHASE','DPHASE'}; name = {'Delay','Phase','DPhase'};
txt = '';
f = which('Main_DPD_TIME_remote_user');
if ~isempty(f), txt = fileread(f); end
for i = 1:3
    if ~isempty(C.(key{i})), continue, end
    t = regexp(txt, ['(?:^|\n)[ \t]*' name{i} '[ \t]*=[ \t]*([-+]?[\d.]+(?:[eE][-+]?\d+)?)[ \t]*[;,%\r\n]'], 'tokens');
    if isempty(t)
        C.(key{i}) = 0;
        fprintf('주의: %s 값을 예제 파일에서 찾지 못해 0을 씁니다.\n', name{i});
    else
        C.(key{i}) = str2double(t{end}{1});
    end
end
end

function tune(x, TX0, PARAM, C, tunefile)
% 위상만 45도 간격으로 훑어, 서버가 잰 평균 출력 전력이 가장 큰 값을 저장한다
ph = 0:45:315; p = nan(size(ph)); fails = 0;
for i = 1:numel(ph)
    D = C; D.PHASE = ph(i);
    fprintf('[%d/%d] Phase %d도: 측정 중...\n', i, numel(ph), ph(i));
    try
        M = measure(x, TX0, PARAM, D);
        p(i) = M.pout_dBm; fails = 0;
        fprintf('      평균 출력 %.2f dBm, 효율 %.1f%%, NMSE %.2f dB\n', p(i), M.eff, M.nmse_linear_dB);
    catch err
        fails = fails + 1;
        fprintf(2, '      실패: %s\n', explain(err));
        if fails >= 2, error('두 번 연속 실패해 멈춥니다. 잠시 뒤 다시 실행하세요.'); end
    end
    if i < numel(ph), pause(C.PAUSE); end
end
if all(isnan(p)), error('출력 전력 값을 받지 못했습니다.'); end
[~, i] = max(p); phase = ph(i);
save(tunefile, 'phase', 'ph', 'p', '-v7');
fprintf('\n출력이 가장 큰 위상: %d도 (%.2f dBm). 저장했으며 다음 run에서 자동으로 씁니다.\n', phase, p(i));
end

function tune_delay(x, TX0, PARAM, C, out, delayfile)
% 두 입력의 상대 위상을 0, 90, 180, 270도로 바꿔 주파수별 이득을 재면
%   |H(f)|^2 = A(f) + B(f) cos(psi - psi0(f))
% 에서 두 신호가 가장 잘 더해지는 위상 psi0(f)를 얻는다. psi0(f)의 기울기가 필요한 지연이다.
bw = 5e6; fc = (-100:5:100).' * 1e6;
[sp, sd] = probe_shaping(x, PARAM, fc, bw, C.FS);   % 설정값 1도, 1샘플이 만드는 실제 위상
ph = 0:90:270; G = nan(numel(fc), 4);
for i = 1:4
    D = C; D.PHASE = ph(i);
    [M, G(:,i)] = scan_point(x, TX0, PARAM, D, out, sprintf('d_phase%03d', ph(i)), fc, bw, i, 5);
    if i == 1, M0 = M; end
end
psi = sp * ph;                                % 라디안
P = 10.^(G/10);
K = [ones(4,1), cos(psi(:)), sin(psi(:))];
ab = (K \ P.').';                             % 주파수별 A, B cos(psi0), B sin(psi0)
best = -inf;
for d = -20:20
    for a = 0:5:355
        q = sp*a + sd*d*fc;
        h = ab(:,1) + ab(:,2).*cos(q) + ab(:,3).*sin(q);
        v = mean(10*log10(max(h, 1e-3*max(P(:)))));
        if v > best, best = v; delay = d; phase = a; pred = 10*log10(max(h, 1e-3*max(P(:)))); end
    end
end
fprintf('\n예측한 최적 설정: Delay %d, Phase %d도. 대역 평균 이득 %+.2f dB, 대역 내 이득 편차 %.1f -> %.1f dB\n', ...
        delay, phase, best - mean(G(:,1)), max(G(:,1)) - min(G(:,1)), max(pred) - min(pred));
if abs(delay) == 20, fprintf('주의: 지연이 탐색 범위(+-20샘플)의 끝입니다.\n'); end
D = C; D.DELAY = delay; D.PHASE = phase;
[M, g] = scan_point(x, TX0, PARAM, D, out, sprintf('d_best_%d_%d', delay, phase), fc, bw, 5, 5);
fprintf('\n%-14s %12s %10s %16s %16s\n', '설정', '출력(dBm)', '효율(%)', '평균 이득(dB)', '이득 편차(dB)');
fprintf('%-14s %12.2f %10.1f %16.2f %16.2f\n', '지금 (0, 0도)', M0.pout_dBm, M0.eff, mean(G(:,1)), max(G(:,1)) - min(G(:,1)));
fprintf('%-14s %12.2f %10.1f %16.2f %16.2f\n', sprintf('(%d, %d도)', delay, phase), M.pout_dBm, M.eff, mean(g), max(g) - min(g));
f_MHz = fc/1e6; gain_scan = G; gain_best = g; %#ok<NASGU>
if mean(g) > mean(G(:,1)) + 0.3
    save(delayfile, 'delay', 'phase', 'f_MHz', 'ph', 'gain_scan', 'gain_best', '-v7');
    fprintf('\n새 설정이 더 좋아 저장했습니다. 이어서 weblab_measure(''run2'')를 실행하세요.\n');
else
    save(fullfile(out, 'tuned_delay_rejected.mat'), 'delay', 'phase', 'f_MHz', 'ph', 'gain_scan', 'gain_best', '-v7');
    fprintf('\n새 설정이 지금보다 뚜렷하게 좋지 않아 바꾸지 않습니다. run2는 필요 없습니다.\n');
end
end

function [M, g] = scan_point(x, TX0, PARAM, D, out, name, fc, bw, i, n)
% 한 설정을 측정하고 주파수별 이득(dB)을 구한다. 이미 측정한 점은 다시 쓴다
f = fullfile(out, [name '.mat']);
if exist(f, 'file') && same_setting(f, D)
    fprintf('[%d/%d] Delay %g, Phase %g도: 이미 있음\n', i, n, D.DELAY, D.PHASE);
    M = load(f);
else
    fprintf('[%d/%d] Delay %g, Phase %g도: 측정 중...\n', i, n, D.DELAY, D.PHASE);
    try
        M = measure(x, TX0, PARAM, D);
    catch err
        error('%s\n같은 명령을 다시 실행하면 이어서 측정합니다.', explain(err));
    end
    if isempty(M.y), error('RX에서 출력 파형을 찾지 못했습니다.'); end
    M.name = name;
    save_atomic(f, M);
    fprintf('      평균 출력 %.2f dBm, 효율 %.1f%%\n', M.pout_dBm, M.eff);
    if i < n, pause(D.PAUSE); end
end
y = double(M.y(:)); u = double(M.x(:));
m = min(numel(y), numel(u));
g = 10*log10(band_sum(abs(fft(y(1:m))).^2, fc, bw, D.FS) ./ band_sum(abs(fft(u(1:m))).^2, fc, bw, D.FS));
end

function s = band_sum(v, fc, bw, fs)
N = numel(v); f = (0:N-1).'; f(f >= N/2) = f(f >= N/2) - N; f = f*fs/N;
s = zeros(size(fc));
for i = 1:numel(fc), s(i) = sum(v(abs(f - fc(i)) <= bw/2)); end
end

function [sp, sd] = probe_shaping(x, PARAM, fc, bw, fs)
% LMBA_shaping_function의 부호 규약을 계산으로 확인한다 (측정하지 않음)
R0 = ratio(0, 0);
r = ratio(0, 90) ./ R0;  sp = angle(mean(r./abs(r))) / 90;
r = ratio(1, 0) ./ R0;   t = angle(r);
sd = sum(t.*fc) / sum(fc.^2);                 % 지연 1샘플의 위상 기울기 (rad/Hz)
if abs(abs(sp) - pi/180) > 0.1*pi/180 || abs(abs(sd) - 2*pi/fs) > 0.1*2*pi/fs
    error('LMBA_shaping_function의 동작이 예상과 다릅니다 (위상 %.4g, 지연 %.4g). 이 내용을 알려 주세요.', sp*180/pi, sd*fs/(2*pi));
end
    function q = ratio(d, a)
        [b, c] = LMBA_shaping_function(x, PARAM, d, a, 0);
        B = fft(b(:)); K = fft(c(:));
        q = band_sum(K.*conj(B), fc, bw, fs) ./ band_sum(abs(B).^2, fc, bw, fs);
    end
end

function save_atomic(f, M)
% 저장 도중에 끊겨도 깨진 파일이 남지 않게 한다
t = [f '.tmp'];
save(t, '-struct', 'M', '-v7');
movefile(t, f, 'f');
end

function summarize(out, C)
% 측정별 NMSE, 반복 측정의 차이, 버스트 직후의 이득 변화를 표로 저장한다
F = dir(fullfile(out, 'm_*.mat'));
fid = fopen(fullfile(out, 'summary.csv'), 'w');
fprintf(fid, 'name,y_field,samples,pout_dBm,eff_percent,nmse_linear_dB,repeat_nmse_dB,burst_gain_change_dB\n');
fprintf('\n%-18s %10s %10s %12s %14s\n', '측정', '출력(dBm)', 'NMSE(dB)', '반복차이(dB)', '버스트변화(dB)');
for i = 1:numel(F)
    M = load(fullfile(out, F(i).name));
    rep = NaN; bst = NaN;
    if ~isempty(M.y)
        a = align_to(M.y, M.x); M.x = double(M.x);
        g = regexprep(F(i).name, '_r\d+\.mat$', '_r1.mat');
        if ~strcmp(g, F(i).name) && exist(fullfile(out, g), 'file')
            R = load(fullfile(out, g));
            if ~isempty(R.y), rep = nmse_gain(a, align_to(R.y, R.x)); end
        end
        if ~isempty(strfind(F(i).name, 'burst')) %#ok<STREMP>
            % 높은 구간이 끝난 직후 2 us의 이득을, 높은 구간이 시작되기 직전 5 us와 비교
            n = numel(a); x = M.x(:); b = round(3*n/4); s = round(n/2);
            q1 = b + (1:round(2e-6*C.FS));  q2 = s - round(5e-6*C.FS) + 1 : s;
            if q1(end) <= n && q2(1) >= 1
                G = @(q) abs((x(q)' * a(q)) / (x(q)' * x(q)));
                bst = 20*log10(G(q1) / G(q2));
            end
        end
    end
    fprintf('%-18s %10.2f %10.2f %12.2f %14.3f\n', M.name, M.pout_dBm, M.nmse_linear_dB, rep, bst);
    fprintf(fid, '%s,%s,%d,%.3f,%.2f,%.4f,%.4f,%.4f\n', M.name, M.y_field, numel(M.y), M.pout_dBm, M.eff, M.nmse_linear_dB, rep, bst);
end
fclose(fid);
fprintf('\n저장 위치: %s\n', out);
end
