"""
실측 GaN PA(WebLAB4all)의 PA 모델링 비교: GMP, MLP, TCN을 같은 계산량에서 비교한다.

질문
  1) 같은 계산량에서 TCN이 MLP보다 정확한가?
  2) TCN의 과거 길이는 몇 샘플이면 충분한가? (30, 62, 126, 510)

데이터: weblab_data/m_ofdm_p100_r1.mat 등. 반복 측정 2회를 정렬해 평균한 출력을 목표로 쓴다.
  983,040샘플을 시간순으로 학습 60 % / 검증 10 % / 시험 30 %로 나누고, 경계마다 1,024샘플을 버린다.
모델
  mp   : 선형 FIR 65탭 + 메모리 다항식 (모든 신경망의 바탕. 학습 데이터로 구한 뒤 고정)
  gmp  : 엇갈린 포락선 항을 더한 GMP
  gmpR : gmp + 포락선 상태 (평균 추종형과 피크 유지형, T = 8, 32)
  gmpX : 항을 크게 늘린 gmpR (약 1만 MAC. 신경망과 같은 계산량의 다항식)
  mlpM : mp + MLP. 현재와 과거 M샘플 입력, 은닉층 2개
  mlpMdD : mlpM과 같지만 은닉층이 D개이고, TCN처럼 둘째 층부터 잔차 연결이 있다.
         mlp16d4, mlp30d4는 tcn30과 층 수가 같고, mlp30d4는 보는 구간(31샘플)까지 같다.
  tcnR : mp + TCN. 커널 3, 층별 잔차 연결, 과거 R샘플
  tcn60d : 과거는 60샘플로 짧지만 층 수는 tcn510과 같은 TCN. 깊이의 효과와 과거 길이의 효과를 구분하기 위한 것
  신경망은 모두 입력(PA 입력과 mp 출력의 I, Q, 크기), 학습 방법, 계산량(mp 포함)이 같고, 미래 8샘플을 본다.
지표 (시험 구간)
  nmse     : 전체 NMSE (dB). 측정 잡음 한계는 noise 열
  nmse_in  : 신호 대역(|f| < 105 MHz)의 NMSE
  nmse_adj : 인접 대역(105 < |f| < 200 MHz)의 오차 전력 / 신호 대역의 출력 전력

사용법 (Colab GPU)
  1) weblab_data 폴더를 /content/drive/MyDrive/NonlinearMemory/MP-DPD+TCN/ 에 올린다 (m_ofdm_*.mat만 있으면 됨).
  2) %run "/content/drive/MyDrive/NonlinearMemory/MP-DPD+TCN/weblab_pa_model.py"      (끊기면 다시 실행)
환경 변수: WEB_LEVELS(p100,p050) WEB_MACS(3000,10000) WEB_NETS WEB_POLYS WEB_SEEDS(1,2,3) WEB_EPOCHS(100)
결과: weblab_model_runs.csv, weblab_model_summary.csv
"""
import os
import re
import math
import time
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import lfilter
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_DIR  = '/content/drive/MyDrive/NonlinearMemory'
MODEL_DIR = os.environ.get('WEB_DIR', os.path.join(BASE_DIR, 'MP-DPD+TCN'))
DATA_DIR  = os.environ.get('WEB_DATA', os.path.join(MODEL_DIR, 'weblab_data'))
_env   = lambda k, d: [v.strip() for v in os.environ.get(k, d).split(',') if v.strip()]
LEVELS = _env('WEB_LEVELS', 'p100,p050')
MACS   = [int(v) for v in _env('WEB_MACS', '3000,10000')]
NETS   = _env('WEB_NETS', 'mlp8,mlp16,mlp32,mlp62,tcn30,tcn62,tcn126,tcn510,tcn60d,mlp8d4,mlp16d3,mlp16d4,mlp30d4')
POLYS  = _env('WEB_POLYS', 'mp,gmp,gmpR,gmpX')
SEEDS  = [int(v) for v in _env('WEB_SEEDS', '1,2,3')]
EPOCHS = int(os.environ.get('WEB_EPOCHS', '100'))
DEV    = 'cuda' if torch.cuda.is_available() else 'cpu'
FS     = 983.04e6
LOOK   = 8                                    # 신경망이 보는 미래 샘플 수 (모든 신경망에 같음)
CTX, HOP, BATCH, LR, WARM = 512, 1024, 8, 2e-3, 50
GUARD  = 1024
C128   = torch.complex128

# ---------------- 데이터 ----------------
def find_file(name):
    for d in (DATA_DIR, os.path.join(MODEL_DIR, 'TIME Remote User', 'weblab_data'), MODEL_DIR):
        if os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    raise FileNotFoundError(f"{name}이 없습니다. PC의 weblab_data 폴더를 {DATA_DIR} 에 올려 주세요.")

def load(level):
    """입력 x, 두 번 측정의 평균 출력 y (둘 다 RMS 1), 평균 출력의 측정 잡음 (dB)"""
    out = []
    for r in (1, 2):
        m = sio.loadmat(find_file(f'm_ofdm_{level}_r{r}.mat'), squeeze_me=True)
        x, y = m['x'].astype(complex), m['y'].astype(complex)
        if x.size != y.size:
            raise ValueError(f'입력({x.size})과 출력({y.size})의 길이가 다릅니다.')
        lag = np.argmax(np.abs(np.fft.ifft(np.fft.fft(y) * np.fft.fft(x).conj())))
        out.append((x, np.roll(y, -lag)))
    x, a, b = out[0][0], out[0][1], out[1][1]
    if not np.allclose(x, out[1][0]):
        raise ValueError('두 측정의 입력 신호가 다릅니다.')
    # 두 측정 사이의 느린 이득·지연 차이를 1 MHz 간격으로 맞춘 뒤 평균
    A, B = np.fft.fft(a), np.fft.fft(b)
    k = np.round(np.fft.fftfreq(x.size, 1 / FS) / 1e6).astype(int)
    k -= k.min()
    c = A * B.conj()
    H = (np.bincount(k, c.real) + 1j * np.bincount(k, c.imag)) / np.bincount(k, np.abs(B) ** 2)
    b = np.fft.ifft(H[k] * B)
    y = (a + b) / 2
    noise = 10 * np.log10(np.mean(np.abs(a - b) ** 2) / 4 / np.mean(np.abs(y) ** 2))
    rms = lambda v: v / np.sqrt(np.mean(np.abs(v) ** 2))
    return rms(x), rms(y), noise

def splits(N):
    a, b = int(0.6 * N), int(0.7 * N)
    return (GUARD, a - GUARD), (a + GUARD, b - GUARD), (b + GUARD, N - GUARD)

# ---------------- 다항식 (신호는 주기적으로 재생되므로 순환 지연을 쓴다) ----------------
def peak_state(a, T):
    r, s = math.exp(-1 / T), 0.0
    for _ in range(2):                        # 두 번 돌려 주기 신호의 정상 상태로
        o = []
        for v in a.tolist():
            s = max(v, s * r)
            o.append(s)
    return np.array(o)

def avg_state(a, T):
    r = math.exp(-1 / T)
    return lfilter([1 - r], [1, -r], np.concatenate([a ** 2, a ** 2]))[a.size:]

class Poly:
    def __init__(self, x, y, sp):
        self.N, self.sp = x.size, sp
        self.x, self.y = (torch.tensor(v, device=DEV, dtype=C128) for v in (x, y))
        self.xn, self.st = x, None
    def states(self):
        """|x|와, 선형 응답을 거친 |u|에서 만든 포락선 상태"""
        if self.st is None:
            c = self.fit('lin')[0].cpu().numpy()
            h = np.zeros(self.N, complex)
            h[np.arange(-16, 49) % self.N] = c
            u = np.fft.ifft(np.fft.fft(self.xn) * np.fft.fft(h))
            u /= np.sqrt(np.mean(np.abs(u) ** 2))
            z = lambda e: torch.tensor((e - e.mean()) / e.std(), device=DEV)
            self.st = [z(f(a, T)) for a in (np.abs(self.xn), np.abs(u)) for T in (8, 32) for f in (avg_state, peak_state)]
            self.u = torch.tensor(u, device=DEV, dtype=C128)
        return self.st
    def basis(self, i, kind):
        X = lambda q: self.x[(i - q) % self.N]
        P = [X(q) for q in range(-16, 49)]
        if kind == 'lin':
            return torch.stack(P, 1)
        big = kind == 'gmpX'
        for q in (range(-2, 9) if kind == 'mp' else range(-8, 33) if big else range(-4, 17)):
            v = X(q); a = v.abs()
            P += [v * a ** k for k in range(1, 9 if big else 7)]
        if kind != 'mp':
            L = [l for l in range(-12, 17) if l] if big else [-4, -2, -1, 1, 2, 4]
            for q in range(-4, 13) if big else range(-2, 9):
                v = X(q)
                for l in L:
                    a = X(q + l).abs()
                    P += [v * a ** k for k in range(1, 5 if big else 3)]
        if kind in ('gmpR', 'gmpX'):
            st = self.states()
            U = lambda q: self.u[(i - q) % self.N]
            for e in st:
                e = e[i]
                P += [e * X(q) for q in (0, 1)] + [e * X(0) * X(0).abs() ** 2]
                P += [e * U(0) * U(0).abs() ** k for k in range(3)]
        return torch.stack(P, 1)
    def fit(self, kind):
        i, G, R = torch.arange(*self.sp[0], device=DEV), 0, 0
        for j in i.split(8192):               # 곱은 단정밀도로 나눠 계산하고 배정밀도로 더한다
            A = self.basis(j, kind).to(torch.complex64)
            AH = A.conj().T
            G = G + (AH @ A).to(C128)
            R = R + (AH @ self.y[j].to(torch.complex64)[:, None]).to(C128)
        d = G.diagonal().real.sqrt()
        n, val = len(d), []
        for lam in (1e-6, 1e-5, 1e-4):        # 정칙화는 검증 구간에서 고른다
            c = torch.linalg.solve(G / d[:, None] / d[None] + lam * torch.eye(n, device=DEV), R / d[:, None])[:, 0] / d
            j = torch.arange(*self.sp[1], device=DEV)
            val.append((((self.apply(c, kind, j) - self.y[j]).abs() ** 2).mean().item(), c))
        return min(val, key=lambda t: t[0])[1], n
    def apply(self, c, kind, i=None):
        i = torch.arange(self.N, device=DEV) if i is None else i
        return torch.cat([self.basis(j, kind) @ c for j in i.split(8192)])

# ---------------- 신경망 ----------------
N_IN = 6                                      # x와 mp 출력의 I, Q, 크기
DILS = dict(tcn30=(1, 2, 4, 8), tcn62=(1, 2, 4, 8, 16), tcn126=(1, 2, 4, 8, 16, 32),
            tcn510=(1, 2, 4, 8, 16, 32, 64, 128), tcn60d=(1, 2, 4, 8, 1, 2, 4, 8))

class MLP(nn.Module):
    def __init__(self, M, H):
        super().__init__()
        self.M = M
        self.net = nn.Sequential(nn.Conv1d(N_IN, H, M + 1), nn.ReLU(), nn.Conv1d(H, H, 1), nn.ReLU(), nn.Conv1d(H, 2, 1))
    def forward(self, x):
        return self.net(F.pad(x, (self.M, 0)))

class DeepMLP(nn.Module):
    """은닉층 D개. 둘째 층부터 층의 입력을 출력에 더한다 (TCN과 같은 방식)"""
    def __init__(self, M, w, D):
        super().__init__()
        self.M = M
        self.c = nn.ModuleList([nn.Conv1d(N_IN, w, M + 1)] + [nn.Conv1d(w, w, 1) for _ in range(D - 1)])
        self.net = nn.Sequential(nn.Conv1d(w, 2, 1))
    def forward(self, x):
        h = F.relu(self.c[0](F.pad(x, (self.M, 0))))
        for c in self.c[1:]:
            h = h + F.relu(c(h))
        return self.net(h)

def mlp_shape(name):
    """'mlp16' -> (16, None), 'mlp16d4' -> (16, 4). 형식이 다르면 None"""
    m = re.fullmatch(r'mlp(\d+)(?:d([2-9]))?', name)
    return (int(m[1]), int(m[2]) if m[2] else None) if m and int(m[1]) <= CTX else None

class TCN(nn.Module):
    def __init__(self, dil, w):
        super().__init__()
        self.dil = dil
        self.c = nn.ModuleList([nn.Conv1d(N_IN if i == 0 else w, w, 3, dilation=d) for i, d in enumerate(dil)])
        self.net = nn.Sequential(nn.Conv1d(w, 2, 1))
    def forward(self, x):
        h = None
        for c, d in zip(self.c, self.dil):
            v = F.relu(c(F.pad(x if h is None else h, (2 * d, 0))))
            h = v if h is None else h + v
        return self.net(h)

def build(name, mac):
    """신경망만의 MAC이 mac에 가장 가까운 폭을 고른다"""
    if name.startswith('mlp'):
        M, D = mlp_shape(name)
        cost = lambda w: N_IN * (M + 1) * w + ((D or 2) - 1) * w * w + 2 * w
        make = (lambda w: DeepMLP(M, w, D)) if D else (lambda w: MLP(M, w))
    else:
        dil = DILS[name]
        cost, make = (lambda w: 3 * N_IN * w + (len(dil) - 1) * 3 * w * w + 2 * w), (lambda w: TCN(dil, w))
    w = min(range(2, 400), key=lambda w: abs(cost(w) - mac))
    return make, w, cost(w)

def init(net):
    for m in net.modules():
        if isinstance(m, nn.Conv1d):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    nn.init.zeros_(net.net[-1].weight)        # 처음에는 mp 출력과 같다

def train(name, mac, seed, x, y, base, sp):
    """mp가 남긴 오차(RMS 1로 정규화)를 학습하고, 전체 구간의 예측을 돌려준다"""
    torch.manual_seed(seed)
    ch = lambda v: np.stack([v.real, v.imag, np.abs(v)])
    inp = np.concatenate([ch(np.roll(x, -LOOK)), ch(np.roll(base, -LOOK))])
    mu, sd = inp.mean(1, keepdims=True), inp.std(1, keepdims=True)
    inp = torch.tensor((inp - mu) / sd, dtype=torch.float32, device=DEV)
    r = y - base
    tr = slice(*sp[0])
    s = np.sqrt(np.mean(np.abs(r[tr]) ** 2))
    tgt = torch.tensor(np.stack([r.real, r.imag]) / s, dtype=torch.float32, device=DEV)
    make, w, cost = build(name, mac)
    net = make(w).to(DEV)
    init(net)
    opt = torch.optim.Adam(net.parameters(), LR, eps=1e-7)
    win = torch.arange(CTX + HOP, device=DEV)
    def batch(st):                            # st: 손실 구간의 시작 위치
        i = st[:, None] - CTX + win[None]
        return inp[:, i].transpose(0, 1), tgt[:, i[:, CTX:]].transpose(0, 1)
    loss = lambda st: ((lambda X, T: ((net(X)[:, :, CTX:] - T) ** 2).sum(1).mean())(*batch(st)))
    # CTX는 가드(1,024)보다 짧으므로 학습 문맥이 시험 구간에 닿지 않는다
    n_tr = (sp[0][1] - sp[0][0]) // HOP - 1
    va = torch.arange(sp[1][0], sp[1][1] - HOP, HOP, device=DEV)
    n_up, k, best, bw = n_tr // BATCH * EPOCHS, 0, np.inf, None
    for _ in range(EPOCHS):
        off = int(torch.randint(HOP, (1,)))   # 창의 위치를 매 epoch 바꾼다
        st = sp[0][0] + off + HOP * torch.randperm(n_tr, device=DEV)
        for j in range(0, n_tr - BATCH + 1, BATCH):
            k += 1
            opt.param_groups[0]['lr'] = LR * min(1, k / WARM) * 0.5 * (1 + math.cos(math.pi * k / n_up))
            opt.zero_grad()
            loss(st[j:j + BATCH]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            v = sum(loss(b).item() * len(b) for b in va.split(32)) / len(va)
        if v < best:
            best, bw = v, {a: q.clone() for a, q in net.state_dict().items()}
    net.load_state_dict(bw)
    te, out = torch.arange(sp[2][0], sp[2][1], HOP, device=DEV), []
    with torch.no_grad():
        for b in te.split(32):
            i = (b[:, None] - CTX + win[None]) % x.size
            out.append(net(inp[:, i].transpose(0, 1))[:, :, CTX:].transpose(1, 2).reshape(-1, 2).cpu())
    o = torch.cat(out).numpy()[:sp[2][1] - sp[2][0]].astype(float)
    return base[slice(*sp[2])] + s * (o[:, 0] + 1j * o[:, 1]), w, cost, sum(q.numel() for q in net.parameters())

# ---------------- 지표 ----------------
def metrics(p, y):
    """p, y: 시험 구간의 예측과 실측"""
    e, L = p - y, 4096
    f, win = np.fft.fftfreq(L, 1 / FS), np.hanning(L)
    def psd(v):
        i = np.arange(0, v.size - L + 1, L // 2)[:, None] + np.arange(L)
        return np.mean(np.abs(np.fft.fft(v[i] * win, axis=1)) ** 2, 0)
    E, Y = psd(e), psd(y)
    inb, adj = np.abs(f) < 105e6, (np.abs(f) > 105e6) & (np.abs(f) < 200e6)
    db = lambda a, b: 10 * np.log10(a / b)
    return dict(nmse=db(np.sum(np.abs(e) ** 2), np.sum(np.abs(y) ** 2)), nmse_in=db(E[inb].sum(), Y[inb].sum()),
                nmse_adj=db(E[adj].sum(), Y[inb].sum()))

def main():
    for n in NETS:
        if n not in DILS and not mlp_shape(n):
            raise ValueError(f'알 수 없는 신경망: {n}')
    os.makedirs(MODEL_DIR, exist_ok=True)
    runs = os.path.join(MODEL_DIR, 'weblab_model_runs.csv')
    rows = pd.read_csv(runs).to_dict('records') if os.path.exists(runs) else []
    done = {(r['level'], r['model'], int(r['budget']), int(r['seed']), int(r['epochs'])) for r in rows}
    total = len(LEVELS) * len(MACS) * len(NETS) * len(SEEDS)
    print(f'장치 {DEV}, 신경망 학습 {total}회 예정 (이미 끝난 것은 건너뜀)')
    if DEV == 'cpu':
        print('주의: GPU가 없습니다. Colab의 런타임 유형을 GPU로 바꾸는 것을 권합니다.')
    def save(level, noise, model, budget, seed, ep, mac, npar, width, m, t0):
        rows.append(dict(level=level, model=model, budget=budget, seed=seed, epochs=ep, mac=mac, params=npar, width=width,
                         **m, noise=noise))
        tmp = runs + '.tmp'
        pd.DataFrame(rows).to_csv(tmp, index=False)
        os.replace(tmp, runs)
        print(f"  {level} {model:8s} MAC {mac:6,d} seed {seed}: NMSE {m['nmse']:.2f} dB, 대역 내 {m['nmse_in']:.2f} dB, "
              f"인접 {m['nmse_adj']:.2f} dB ({time.time() - t0:.0f} s)", flush=True)
    for level in LEVELS:
        nets = [(m, n, s) for m in MACS for n in NETS for s in SEEDS if (level, n, m, s, EPOCHS) not in done]
        poly = [p for p in POLYS if (level, p, 0, 0, 0) not in done]
        if not nets and not poly:
            continue
        x, y, noise = load(level)
        sp = splits(x.size)
        print(f'\n{level}: {x.size:,}샘플, 측정 잡음 {noise:.2f} dB')
        P, te = Poly(x, y, sp), slice(*sp[2])
        c, n_mp = P.fit('mp')
        base = P.apply(c, 'mp').cpu().numpy()
        for kind in poly:
            t0 = time.time()
            c, n = P.fit(kind)
            p = P.apply(c, kind, torch.arange(*sp[2], device=DEV)).cpu().numpy()
            save(level, noise, kind, 0, 0, 0, 4 * n, 2 * n, 0, metrics(p, y[te]), t0)
        del P
        for m, n, s in nets:
            t0 = time.time()
            p, w, mac, npar = train(n, m - 4 * n_mp, s, x, y, base, sp)
            save(level, noise, n, m, s, EPOCHS, mac + 4 * n_mp, npar + 2 * n_mp, w, metrics(p, y[te]), t0)
    d = pd.DataFrame(rows)
    d = d[(d.budget == 0) | (d.epochs == EPOCHS)]
    g = d.groupby(['level', 'budget', 'model']).agg(n=('nmse', 'size'), width=('width', 'first'), mac=('mac', 'first'),
        params=('params', 'first'), nmse_mean=('nmse', 'mean'), nmse_std=('nmse', 'std'), nmse_in_mean=('nmse_in', 'mean'),
        nmse_adj_mean=('nmse_adj', 'mean'), noise=('noise', 'first')).reset_index().sort_values(['level', 'budget', 'nmse_mean'])
    g.to_csv(os.path.join(MODEL_DIR, 'weblab_model_summary.csv'), index=False)
    print('\n' + g.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    print('\n요약 (NMSE 평균, dB. 음수이면 TCN이 더 정확함)')
    for (lv, b), q in g[g.budget > 0].groupby(['level', 'budget']):
        t, l = (q[q.model.str.startswith(k)].nsmallest(1, 'nmse_mean') for k in ('tcn', 'mlp'))
        o = g[(g.level == lv) & (g.budget == 0) & (g.mac <= 1.1 * b)].nsmallest(1, 'nmse_mean')
        if len(t) and len(l) and len(o):
            t, l, o = t.iloc[0], l.iloc[0], o.iloc[0]
            print(f'  {lv}, {b:,} MAC: {t.model} {t.nmse_mean:.2f} | {l.model} {l.nmse_mean:.2f} (차이 {t.nmse_mean - l.nmse_mean:+.2f}) '
                  f'| {o.model} {o.nmse_mean:.2f} (차이 {t.nmse_mean - o.nmse_mean:+.2f})')

if __name__ == '__main__':
    main()
