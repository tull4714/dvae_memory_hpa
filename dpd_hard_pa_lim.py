"""
MP-DPD가 부족한 PA에서 DPD 비교 (PyTorch, 한 파일로 실행)

목적: 메모리가 길거나 다항식으로 표현하기 어려운 PA에서, 신경망 DPD가 '같은 DLA 손실로 학습한' MP/GMP-DPD보다
      정확한지 확인한다. 모든 DPD는 같은 학습 신호, 같은 손실 mean|x - PA(z)|^2 (G = 1), 같은 평가 신호를 쓴다.

PA (입력 정규화 u = z/s, IBO는 원신호 기준 공칭값, A_SAT = 0.758, 최대 출력 약 0.55)
  mp  : Ding 5차 메모리 다항식 + 제한기 (논문의 PA)
  wh  : Wiener-Hammerstein, 3탭 + 3탭 FIR
  whl : Wiener-Hammerstein, 8탭 + 8탭 FIR (메모리가 김)
  gan : wh + 트래핑 모형 (이득·위상이 과거 24샘플 포락선 전력의 지수 가중 평균에 따라 변함)
  doh : Doherty형 (피크 증폭기가 켜지는 진폭 0.28에서 이득·위상이 꺾임) + 3탭 FIR
  ※ 측정한 PA가 아니라 합성 모형이다.
DPD
  mp45 : 메모리 다항식 (K 1~9 짝수 포함, Q = 4, 계수 45개)          gmp : 교차항 포함 (계수 195개)
  vtae_raw  : 기존 VT-AE (정규화하지 않은 기저)
  vtae_nb   : 기저 없음
  vtae_norm : 기저를 단위 전력으로 정규화 (평균 전력 1인 복소 가우시안: E|x|^(2m) = m!)
  vtae_hyb  : 제안 기법 MP-DPD+TCN. z = MP-DPD(x) + TCN(정규화 기저). MP 계수는 고정, TCN 마지막 층은 0에서 시작
  transformer : 논문의 블록형 Transformer (L = 64, 166,786 파라미터)
모든 DPD의 출력 진폭은 같은 상한(mp PA: A_SAT, 나머지: 1.5·A_SAT)으로 제한한다.
기존 학습 파일과 다른 점: 64샘플 시퀀스마다 메모리를 0에서 시작하지 않고, 앞 64샘플을 문맥으로 주고 뒤 192샘플로 손실을
계산한다 (메모리가 긴 PA에서 필요). 배치의 손실 샘플 수(약 32,768)와 학습률·epoch은 기존과 같고, 조기 종료 없이
검증 손실이 가장 작은 가중치를 쓴다. Transformer도 같은 256샘플 창(64샘플 블록 4개)으로 학습한다.

사용법 (Colab, GPU 런타임):
    %run /content/drive/MyDrive/NonlinearMemory/MP-DPD+TCN/dpd_hard_pa_lim.py
  이미 끝난 조건은 결과 CSV를 보고 건너뛰므로, 끊기면 같은 셀을 다시 실행하면 된다.
결과: MP-DPD+TCN/hard_pa_lim_runs.csv (학습 한 번에 한 줄), hard_pa_lim_summary.csv (평균·표준편차)
"""
import os
import time
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize

# ================= 설정 (환경변수로도 바꿀 수 있음) =================
BASE_DIR  = '/content/drive/MyDrive/NonlinearMemory'
MODEL_DIR = os.environ.get('HARD_DIR', os.path.join(BASE_DIR, 'MP-DPD+TCN'))
os.makedirs(MODEL_DIR, exist_ok=True)
_env = lambda k, d: os.environ.get(k, d).split(',')
CASES     = [(c.split(':')[0], float(c.split(':')[1])) for c in _env('HARD_CASES', 'gan:10,whl:10,doh:10,mp:8')]  # PA:IBO
FRACTIONS = [float(v) for v in _env('HARD_FRACTIONS', '0.01,0.02')]        # 100,000 심볼 학습 신호 중 비율
MODELS    = _env('HARD_MODELS', 'mp45,gmp,vtae_raw,vtae_norm,vtae_hyb,transformer')
SEEDS     = [int(v) for v in _env('HARD_SEEDS', '1,2,3,4,5')]
EPOCHS    = int(os.environ.get('HARD_EPOCHS', '100'))
EVAL_SYM  = int(os.environ.get('HARD_EVAL', '100000'))                    # 평가 OFDM 심볼 수 (seed 2)
FIT_MAX   = 409600                                                        # MP/GMP 식별에 쓰는 최대 샘플 수
CTX, HOP, BATCH = 64, 192, 170
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

# ================= PA =================
A_SAT, A0 = 0.7579675282, 0.55
_c10 = 1.0513 + 0.0904j
DING = {(0, 0): _c10, (2, 0): -0.0542 - 0.2900j, (4, 0): -0.9657 - 0.7028j,
        (0, 1): -0.0680 - 0.0023j, (2, 1): 0.2234 + 0.2317j, (4, 1): -0.2451 - 0.3735j,
        (0, 2): 0.0289 - 0.0054j, (2, 2): -0.0621 - 0.0932j, (4, 2): 0.1229 + 0.1508j}
DING = {k: v / _c10 for k, v in DING.items()}
H1, H2   = [0.90, 0.08, 0.02], [0.92, 0.06, 0.02]
H1L, H2L = [0.80, 0.10, -0.06, 0.08, 0.04, -0.02, 0.04, 0.02], [0.82, 0.10, -0.04, 0.06, 0.02, 0.02, -0.01, 0.03]
TRAP = np.exp(-np.arange(1, 25) / 8.0); TRAP = TRAP / TRAP.sum()

def delay(a, q):
    return a if q == 0 else F.pad(a, (q, 0))[:, :a.shape[1]]

def fir(I, Q, h):
    return sum(float(c) * delay(I, q) for q, c in enumerate(h)), sum(float(c) * delay(Q, q) for q, c in enumerate(h))

def pa_ch(z, name, ibo):
    """z: (B, 2, T), 원신호 평균 전력 1 기준 → PA 출력"""
    s = math.sqrt(10 ** (ibo / 10)) / A_SAT
    I, Q = z[:, 0] / s, z[:, 1] / s
    if name == 'mp':
        m = torch.sqrt(I * I + Q * Q + 1e-12)
        l = torch.clamp(A_SAT / m, max=1.0)
        I, Q = I * l, Q * l
        yr = yi = 0
        for (k, q), c in DING.items():
            a, b = delay(I, q), delay(Q, q)
            g = (a * a + b * b) ** (k // 2) if k else 1.0
            yr, yi = yr + (c.real * a - c.imag * b) * g, yi + (c.real * b + c.imag * a) * g
        return torch.stack([yr * s, yi * s], 1)
    h1, h2 = (H1L, H2L) if name == 'whl' else (H1, H2)
    I, Q = fir(I, Q, h1)
    r2 = I * I + Q * Q
    p = 3.0 if name == 'doh' else 2.0
    g = (1 + (r2 / A0 ** 2) ** p) ** (-1 / (2 * p))                       # Rapp AM/AM
    phi = 4.0033 * r2 / (1 + 9.104 * r2)                                  # Saleh AM/PM
    if name == 'doh':
        k = torch.sigmoid((torch.sqrt(r2 + 1e-12) - 0.28) / 0.03)
        g, phi = g * (1 - 0.12 * k), 0.35 * k + 0.3 * r2
    if name == 'gan':
        t = sum(float(c) * delay(r2, j + 1) for j, c in enumerate(TRAP))
        t = t / (t + 0.0909)
        g, phi = g * (1 - 0.15 * t), phi + 0.20 * t
    c, sn = torch.cos(phi), torch.sin(phi)
    I, Q = fir(g * (I * c - Q * sn), g * (I * sn + Q * c), h2)
    return torch.stack([I * s, Q * s], 1)

to_ch = lambda x: np.stack([x.real, x.imag], 0).astype(np.float32)

@torch.no_grad()
def pa_np(x, name, ibo, chunk=1 << 20, ov=64):
    out = []
    for a in range(0, x.size, chunk):
        lo = max(0, a - ov)
        y = pa_ch(torch.tensor(to_ch(x[lo:a + chunk]), device=DEV)[None], name, ibo)[0, :, a - lo:].cpu().numpy()
        out.append(y[0] + 1j * y[1])
    return np.concatenate(out)

# ================= 신호와 지표 =================
def ofdm(n_sym, seed, n_total=None):
    """make_memory_hpa_data.py(seed 1) / 평가 파일(seed 2)과 같은 신호의 앞 n_sym 심볼. 평균 전력 1로 정규화"""
    D = 64 * (n_total or n_sym)
    r = np.random.RandomState(seed)
    a, b = r.rand(1, D), r.rand(1, D)
    sp = (((-2 * np.trunc(a * 4) + 3) + 1j * (-2 * np.trunc(b * 4) + 3)) / np.sqrt(10)).reshape(64, -1)[:, :n_sym]
    x = (256 * np.fft.ifft(np.concatenate((sp[:32], np.zeros((192, n_sym)), sp[32:])), axis=0)).reshape(-1, order='F')
    rms = np.sqrt(np.mean(np.abs(x) ** 2))
    return x / rms, sp.reshape(-1).copy(), rms

def metrics(z, x, tx, rms, name, ibo):
    y = pa_np(z, name, ibo)
    f = np.fft.fft((rms * y / 256).reshape(256, -1, order='F'), axis=0)
    r = np.concatenate((f[:32], f[224:])).reshape(-1)
    g = np.vdot(tx, r) / np.vdot(tx, tx)
    P = np.mean(np.abs(f) ** 2, axis=1)
    main = P[:32].sum() + P[224:].sum()
    return {'evm': 100 * np.sqrt(np.mean(np.abs(r / g - tx) ** 2) / np.mean(np.abs(tx) ** 2)), 'gain': abs(g),
            'acpr': 10 * np.log10(max(P[32:96].sum(), P[160:224].sum()) / main),
            'nmse_db': 10 * np.log10(np.mean(np.abs(y - x) ** 2)),
            'ibo_act': ibo - 10 * np.log10(np.mean(np.abs(z) ** 2)),
            'papr_in': 10 * np.log10(np.max(np.abs(z) ** 2) / np.mean(np.abs(z) ** 2))}

# ================= MP / GMP-DPD (DLA) =================
def dly(x, q):
    return x if q == 0 else np.concatenate([np.zeros(q, x.dtype), x[:-q]])

def basis(x, kind):
    K, Qm = 9, (4 if kind == 'mp45' else 8)
    cols = [dly(x, q) * np.abs(dly(x, q)) ** k for q in range(Qm + 1) for k in range(K)]
    if kind == 'gmp':
        A = np.abs(x)
        for q in range(4):
            xd = dly(x, q)
            lags = [dly(A, q + l) for l in range(1, 9)] + [dly(A, q - l) for l in range(1, q + 1)]
            cols += [xd * a ** k for a in lags for k in (1, 2, 4)]
    return np.stack(cols, 1)

def z_max(name, ibo):
    """MP/GMP-DPD 출력 진폭 상한: 제한기가 있는 mp PA는 A_SAT·s (PA 출력은 바뀌지 않음), 나머지는 1.5·A_SAT·s"""
    return (1.0 if name == 'mp' else 1.5) * math.sqrt(10 ** (ibo / 10))

def limit_np(u, name, ibo):
    um = z_max(name, ibo)
    m = np.abs(u)
    return np.where(m > um, u * um / np.maximum(m, 1e-12), u)

def poly_fit(x, name, ibo, kind, iters=800):
    """ILC로 초기값을 잡고, 신경망과 같은 손실을 계수에 대해 L-BFGS로 최소화"""
    x = x[:FIT_MAX]
    P = basis(x, kind)
    R = np.linalg.qr(P, mode='r') / np.sqrt(x.size)
    Ri = np.linalg.inv(R)
    P = (P @ Ri).astype(np.complex64)
    u = x.copy()
    for _ in range(20):
        u = limit_np(u + 0.6 * (x - pa_np(u, name, ibo)), name, ibo)
    b = P.conj().T @ u.astype(np.complex64) / x.size
    Pr, Pi = torch.tensor(P.real, device=DEV), torch.tensor(P.imag, device=DEV)
    t, m, um = torch.tensor(to_ch(x), device=DEV), b.size, z_max(name, ibo)
    def fun(v):
        v = torch.tensor(v.astype(np.float32), device=DEV, requires_grad=True)
        z = torch.stack([Pr @ v[:m] - Pi @ v[m:], Pr @ v[m:] + Pi @ v[:m]], 0)
        z = z * torch.clamp(um / torch.sqrt((z ** 2).sum(0, keepdim=True) + 1e-20), max=1.0)
        l = ((pa_ch(z[None], name, ibo)[0] - t) ** 2).sum(0).mean()
        l.backward()
        return l.item(), v.grad.cpu().numpy().astype(float)
    v = minimize(fun, np.r_[b.real, b.imag], jac=True, method='L-BFGS-B',
                 options=dict(maxiter=iters, maxfun=2 * iters, ftol=1e-11, gtol=1e-10)).x
    return Ri @ (v[:m] + 1j * v[m:])

def poly_apply(x, c, kind, name, ibo, chunk=1 << 18):
    out = []
    for a in range(0, x.size, chunk):
        lo = max(0, a - 32)
        out.append(basis(x[lo:a + chunk], kind)[a - lo:] @ c)
    return limit_np(np.concatenate(out), name, ibo)

# ================= 신경망 DPD =================
class CausalConv(nn.Module):
    def __init__(self, i, o, d):
        super().__init__()
        self.c, self.p = nn.Conv1d(i, o, 3, dilation=d), 2 * d
    def forward(self, x):
        return F.relu(self.c(F.pad(x, (self.p, 0))))

class VTAE(nn.Module):
    """입력 (B, 2 또는 4, T). hybrid이면 채널 2, 3이 미리 계산한 MP-DPD 출력"""
    def __init__(self, kind):
        super().__init__()
        self.kind, self.hyb = kind, kind == 'vtae_hyb'
        self.net = nn.Sequential(CausalConv(2 if kind == 'vtae_nb' else 14, 64, 1), CausalConv(64, 64, 2),
                                 CausalConv(64, 128, 4), CausalConv(128, 128, 8), nn.Conv1d(128, 64, 1),
                                 CausalConv(64, 128, 1), CausalConv(128, 64, 2), CausalConv(64, 64, 4), nn.Conv1d(64, 2, 1))
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
        if self.hyb:
            nn.init.zeros_(self.net[-1].weight)
    def feats(self, x):
        f = [x[:, 0], x[:, 1]]
        for q in range(3):
            a, b = delay(x[:, 0], q), delay(x[:, 1], q)
            m = a * a + b * b
            for k in (2, 4):
                g = m ** (k // 2)
                if self.kind != 'vtae_raw':
                    g = g / math.sqrt(math.factorial(k + 1))
                f += [a * g, b * g]
        return torch.stack(f, 1)
    def forward(self, x):
        h = x[:, :2] if self.kind == 'vtae_nb' else self.feats(x)
        return self.net(h) + (x[:, 2:] if self.hyb else x[:, :2])

class Attn(nn.Module):
    """Keras MultiHeadAttention(num_heads=4, key_dim=64)와 같은 구조"""
    def __init__(self, d=64, h=4, k=64):
        super().__init__()
        self.h, self.k = h, k
        self.q, self.kv, self.o = nn.Linear(d, h * k), nn.Linear(d, 2 * h * k), nn.Linear(h * k, d)
    def forward(self, x):
        B, T, _ = x.shape
        sp = lambda a: a.view(B, T, self.h, self.k).transpose(1, 2)
        k, v = self.kv(x).chunk(2, -1)
        y = F.scaled_dot_product_attention(sp(self.q(x)), sp(k), sp(v))
        return self.o(y.transpose(1, 2).reshape(B, T, -1))

class Transformer(nn.Module):
    """64샘플 블록마다 독립 처리, 잔차 출력 없음 (dvae_curriculum.build_transformer_conventional과 같은 구조)"""
    def __init__(self, L=64, d=64):
        super().__init__()
        self.L = L
        self.inp, self.out = nn.Linear(3, d), nn.Linear(d, 2)
        pos, idx = np.arange(L)[:, None], np.arange(d)[None]
        ang = pos / np.power(10000.0, (2 * (idx // 2)) / d)
        self.register_buffer('pe', torch.tensor(np.concatenate([np.sin(ang[:, 0::2]), np.cos(ang[:, 1::2])], -1), dtype=torch.float32))
        self.att = nn.ModuleList([Attn() for _ in range(2)])
        self.ff  = nn.ModuleList([nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, d)) for _ in range(2)])
        self.n1  = nn.ModuleList([nn.LayerNorm(d, eps=1e-6) for _ in range(2)])
        self.n2  = nn.ModuleList([nn.LayerNorm(d, eps=1e-6) for _ in range(2)])
        self.drop = nn.Dropout(0.1)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
    def forward(self, x):
        B, _, T = x.shape
        h = x.transpose(1, 2).reshape(-1, self.L, 2)
        h = self.inp(torch.cat([h, torch.sqrt((h ** 2).sum(-1, keepdim=True) + 1e-12)], -1)) + self.pe
        for i in range(2):
            h = self.n1[i](h + self.drop(self.att[i](h)))
            h = self.n2[i](h + self.drop(self.ff[i](h)))
        return self.out(h).reshape(B, T, 2).transpose(1, 2)

def windows(x):
    n = -(-x.size // HOP)
    x = np.r_[np.zeros(CTX, complex), x, np.zeros(HOP, complex)]
    a = np.stack([x[i * HOP:i * HOP + CTX + HOP] for i in range(n)])
    return np.stack([a.real, a.imag], 1).astype(np.float32)

def limit_ch(z, name, ibo):
    """신경망 DPD 출력에도 MP/GMP-DPD와 같은 진폭 상한을 건다 (학습·평가 모두)"""
    return z * torch.clamp(z_max(name, ibo) / torch.sqrt((z ** 2).sum(1, keepdim=True) + 1e-20), max=1.0)

def train_nn(model, n_sym, seed, name, ibo, coef, x_eval):
    torch.manual_seed(seed)
    ntr, nva = int(0.8 * n_sym), int(0.1 * n_sym)
    x, _, _ = ofdm(ntr + nva, 1, 100000)
    prep = lambda s: torch.tensor(np.concatenate([windows(s), windows(poly_apply(s, coef, 'mp45', name, ibo))], 1)
                                  if model == 'vtae_hyb' else windows(s))
    Xtr, Xva = prep(x[:ntr * 256]).to(DEV), prep(x[ntr * 256:]).to(DEV)
    net = (Transformer() if model == 'transformer' else VTAE(model)).to(DEV)
    opt = torch.optim.Adam(net.parameters(), 1e-3, eps=1e-7)
    loss = lambda b: (((pa_ch(limit_ch(net(b), name, ibo), name, ibo) - b[:, :2])[:, :, CTX:]) ** 2).sum(1).mean()
    best, wait, bw = np.inf, 0, None
    for _ in range(EPOCHS):
        net.train()
        p = torch.randperm(len(Xtr), device=DEV)
        for i in range(0, max(1, len(p) - BATCH + 1), BATCH):
            opt.zero_grad()
            loss(Xtr[p[i:i + BATCH]]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            v = sum(loss(b).item() * len(b) for b in Xva.split(400)) / len(Xva)
        if v < best * (1 - 1e-4):
            best, wait, bw = v, 0, {k: q.clone() for k, q in net.state_dict().items()}
        else:
            wait += 1
            if wait % 5 == 0:
                for g in opt.param_groups:
                    g['lr'] = max(1e-5, g['lr'] / 2)
    net.load_state_dict(bw); net.eval()
    out, big = [], 256 * 4 * HOP * 4                                      # 평가 신호를 나눠서 처리 (앞 문맥 포함)
    with torch.no_grad():
        for a in range(0, x_eval.size, big):
            lo = max(0, a - CTX * 3)
            seg = x_eval[lo:a + big]
            Z = torch.cat([limit_ch(net(b.to(DEV)), name, ibo)[:, :, CTX:].cpu() for b in prep(seg).split(1024)]).transpose(1, 2).reshape(-1, 2).numpy()
            out.append((Z[:seg.size, 0] + 1j * Z[:seg.size, 1])[a - lo:])
    return np.concatenate(out), sum(p.numel() for p in net.parameters())

# ================= 실행 =================
def main():
    runs = os.path.join(MODEL_DIR, 'hard_pa_lim_runs.csv')
    done = pd.read_csv(runs) if os.path.exists(runs) else pd.DataFrame(columns=['pa', 'ibo', 'fraction', 'model', 'seed', 'epochs', 'eval_sym'])
    has = lambda *k: len(done) and bool(((done.pa == k[0]) & (done.ibo == k[1]) & (np.abs(done.fraction - k[2]) < 1e-12) & (done.model == k[3])
                                         & (done.seed == k[4]) & (done.epochs == EPOCHS) & (done.eval_sym == EVAL_SYM)).any())
    x_eval, tx, rms = ofdm(EVAL_SYM, 2)
    print(f"장치 {DEV}, 평가 {EVAL_SYM} 심볼")
    for name, ibo in CASES:
        if not has(name, ibo, 0.0, 'none', 0):
            r = metrics(x_eval, x_eval, tx, rms, name, ibo)
            done = pd.concat([done, pd.DataFrame([dict(pa=name, ibo=ibo, fraction=0.0, model='none', seed=0, epochs=EPOCHS, eval_sym=EVAL_SYM, params=0, **r)])], ignore_index=True)
            print(f"\n[{name}, IBO {ibo:g} dB] DPD 없음 EVM {r['evm']:.3f} %")
        for frac in FRACTIONS:
            n_sym, coef = int(round(frac * 100000)), None
            for model in MODELS:
                poly = model in ('mp45', 'gmp')
                for seed in ([0] if poly else SEEDS):                     # MP/GMP 식별에는 난수가 없음
                    if has(name, ibo, frac, model, seed):
                        continue
                    t0 = time.time()
                    if poly or (model == 'vtae_hyb' and coef is None):
                        kind = model if poly else 'mp45'
                        c = poly_fit(ofdm(int(0.8 * n_sym), 1, 100000)[0], name, ibo, kind)
                        if kind == 'mp45':
                            coef = c
                    if poly:
                        z, npar = poly_apply(x_eval, c, model, name, ibo), c.size
                    else:
                        z, npar = train_nn(model, n_sym, seed, name, ibo, coef, x_eval)
                    r = metrics(z, x_eval, tx, rms, name, ibo)
                    done = pd.concat([done, pd.DataFrame([dict(pa=name, ibo=ibo, fraction=frac, model=model, seed=seed, epochs=EPOCHS,
                                                               eval_sym=EVAL_SYM, params=npar, **r)])], ignore_index=True)
                    done.to_csv(runs, index=False)
                    print(f"  {name} IBO {ibo:g} 데이터 {frac:g} {model:11s} seed {seed}: EVM {r['evm']:.3f} %, |g| {r['gain']:.4f}, "
                          f"ACPR {r['acpr']:.2f} dB, 실제 IBO {r['ibo_act']:.2f} dB ({time.time() - t0:.0f} s)", flush=True)
    s = done[(done.epochs == EPOCHS) & (done.eval_sym == EVAL_SYM)].groupby(['pa', 'ibo', 'fraction', 'model']).agg(
        n=('evm', 'size'), params=('params', 'first'), evm_mean=('evm', 'mean'), evm_std=('evm', 'std'), gain_mean=('gain', 'mean'),
        acpr_mean=('acpr', 'mean'), ibo_act_mean=('ibo_act', 'mean'), papr_in_mean=('papr_in', 'mean')).reset_index()
    s.to_csv(os.path.join(MODEL_DIR, 'hard_pa_lim_summary.csv'), index=False)
    print('\n' + s.to_string(index=False, float_format=lambda v: f'{v:.4g}'))

if __name__ == '__main__':
    main()
