"""
메모리가 긴 트래핑 PA에서 MP-DPD + 신경망 보정의 비교 (같은 계산량)

PA: GaN형 (dpd_hard_pa_lim.py의 'gan')에서 트랩 상태 w[n]만 바꾼다. t = w/(w+0.0909), 이득 (1-0.15t), 위상 +0.20t
  lpT : 평균 추종형. 과거 포락선 전력의 지수 가중 평균 (시상수 T샘플). lp8은 기존 gan과 거의 같음
  pkT : 피크 유지형. w[n] = max_m |v[n-m]|^2 exp(-m/T), m >= 1 (충전은 즉시, 방출은 시상수 T)
다항식 DPD (DLA 식별)
  mp45, gmp, gmpL : 기존과 같음 (gmpL은 포락선 지연 24샘플까지)
  gmpR : gmp + 재귀 포락선 항. e_T = 1차 IIR(|x|^2) - 1, T = 8, 32, 128. x[n-q] e_T^k, x|x|^2 e_T, x|x|^4 e_T
신경망 DPD: 모두 z = MP-DPD(x) + 신경망(x), MP 고정, 마지막 층 0에서 시작, 같은 학습 함수
  tcn   : 커널 3, 확장 1,2,4,...,128 (수용 영역 511+2샘플), 채널 폭 w. MAC = 21 w^2 + 44 w
  mlpM  : I, Q, |x|의 현재와 과거 M샘플, 은닉층 2개
  mlpR  : mlp12 + 재귀 포락선 e_8, e_32, e_128 입력
폭은 각 단계에서 MAC이 같아지도록 정한다. TCN은 층마다 잔차 연결을 둔다. 창: 문맥 768 + 손실 1280샘플.

학습 방식 (모든 신경망에 똑같이 적용, 기존과 다름)
  보정이 0인 출발점 부근에는 손실이 거의 줄지 않는 구간이 있어, '개선이 없으면 학습률을 절반으로' 줄이는 기존 방식은
  깊은 TCN이 벗어나기 전에 학습률을 꺼 버렸다 (Doherty·MP PA에서 하이브리드가 MP-DPD와 같았던 원인 후보).
  → Adam 2e-3, 처음 50회 갱신 동안 선형 증가 뒤 코사인으로 0까지 감소, 배치 8창(손실 10,240샘플), 100 epoch.
    검증 손실이 가장 작은 가중치를 쓴다.

필요한 파일 (같은 폴더): dpd_hard_pa_lim.py, dpd_size_sweep.py
사용법: %run /content/drive/MyDrive/NonlinearMemory/MP-DPD+TCN/dpd_long_memory.py   (끊기면 다시 실행)
결과: long_memory_runs.csv, long_memory_summary.csv
"""
import os
import sys
import time
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import lfilter
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _m in ('dpd_hard_pa_lim', 'dpd_size_sweep'):
    sys.modules.pop(_m, None)
import dpd_size_sweep as W                                  # gmpL 기저, MLP
D = W.D                                                     # dpd_hard_pa_lim (같은 모듈 객체를 써야 함)

_env   = lambda k, d: [v for v in os.environ.get(k, d).split(',') if v]
CASES  = _env('LONG_CASES', 'lp8,lp32,lp64,lp128,pk8,pk32,pk64,pk128,whl,doh,mp')
MACS   = [int(v) for v in _env('LONG_MACS', '10000')]
NETS   = _env('LONG_NETS', 'tcn,mlp12,mlp46,mlpR')
POLYS  = _env('LONG_POLYS', 'mp45,gmp,gmpL,gmpR')
SEEDS  = [int(v) for v in _env('LONG_SEEDS', '1,2,3,4,5')]
FRAC   = float(os.environ.get('LONG_FRACTION', '0.02'))
REF    = int(os.environ.get('LONG_REF', '500'))              # 참고 한계 계산에 쓰는 심볼 수 (0이면 생략)
D.CTX, D.HOP = 768, 1280
BATCH, LR, WARM = 8, 2e-3, 50
ibo_of = lambda name: 8.0 if name == 'mp' else 10.0
ENV_T  = (8, 32, 128)

# ---------------- PA ----------------
def trap_state(r2, name):
    T, kind = float(name[2:]), name[:2]
    x = F.pad(r2, (1, 0))[:, :-1]                            # m >= 1
    if kind == 'lp':
        n = int(6 * T)
        h = torch.exp(-torch.arange(n, device=r2.device, dtype=r2.dtype) / T)
        L = r2.shape[1] + n
        return torch.fft.irfft(torch.fft.rfft(x, L) * torch.fft.rfft(h / h.sum(), L), L)[:, :r2.shape[1]]
    s = 1                                                    # 피크 유지: 2배씩 넓혀 가며 최대값
    while s < 8 * T:
        x = torch.maximum(x, F.pad(x, (s, 0))[:, :-s] * math.exp(-s / T))
        s *= 2
    return x

_pa_ch = D.pa_ch
def pa_ch(z, name, ibo):
    if name[:2] not in ('lp', 'pk'):
        return _pa_ch(z, name, ibo)
    s = math.sqrt(10 ** (ibo / 10)) / D.A_SAT
    I, Q = D.fir(z[:, 0] / s, z[:, 1] / s, D.H1)
    r2 = I * I + Q * Q
    w = trap_state(r2, name)
    t = w / (w + 0.0909)
    g = (1 + (r2 / D.A0 ** 2) ** 2) ** -0.25 * (1 - 0.15 * t)
    phi = 4.0033 * r2 / (1 + 9.104 * r2) + 0.20 * t
    c, sn = torch.cos(phi), torch.sin(phi)
    I, Q = D.fir(g * (I * c - Q * sn), g * (I * sn + Q * c), D.H2)
    return torch.stack([I * s, Q * s], 1)
D.pa_ch = pa_ch
_pa_np = D.pa_np
D.pa_np = lambda x, name, ibo: _pa_np(x, name, ibo, ov=2048)

# ---------------- 다항식 ----------------
def envelopes(x):
    """1차 IIR로 구한 느린 포락선 전력 - 1 (상태 초깃값은 평균 1). 샘플마다 곱셈 몇 번이면 됨"""
    p, out = np.abs(x) ** 2, []
    for T in ENV_T:
        a = math.exp(-1 / T)
        out.append(lfilter([1 - a], [1, -a], p, zi=[a])[0] - 1)
    return out

_basis = D.basis                                              # dpd_size_sweep의 판 (gmpL 포함)
def basis(x, kind):
    if kind != 'gmpR':
        return _basis(x, kind)
    cols, p = [_basis(x, 'gmp')], np.abs(x) ** 2
    ext = []
    for e in envelopes(x):
        ext += [D.dly(x, q) * e ** k for q in range(3) for k in (1, 2)] + [x * p * e, x * p * p * e]
    return np.concatenate([cols[0], np.stack(ext, 1)], 1)
D.basis = basis

def poly_apply(x, c, kind, name, ibo, chunk=1 << 18):
    out = []
    for a in range(0, x.size, chunk):
        lo = max(0, a - 2048)
        out.append(basis(x[lo:a + chunk], kind)[a - lo:] @ c)
    return D.limit_np(np.concatenate(out), name, ibo)
D.poly_apply = poly_apply

# ---------------- 신경망 ----------------
class LongTCN(D.VTAE):
    DIL = (1, 2, 4, 8, 16, 32, 64, 128)
    def __init__(self, w):
        super().__init__('vtae_hyb')
        L = [D.CausalConv(14 if i == 0 else w, w, d) for i, d in enumerate(self.DIL)]
        self.net = nn.Sequential(*L, nn.Conv1d(w, 2, 1))
        W.init(self)
    def forward(self, x):
        h = self.net[0](self.feats(x))
        for l in self.net[1:-1]:
            h = h + l(h)
        return self.net[-1](h) + x[:, 2:]
tcn_mac = lambda w: 21 * w * w + 44 * w
tcn_width = lambda m: int(round((-44 + math.sqrt(1936 + 84 * m)) / 42))

class MLPR(nn.Module):
    """mlp12 + 재귀 포락선 입력"""
    M = 12
    def __init__(self, H):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(3 * (self.M + 1) + 3, H, 1), nn.ReLU(), nn.Conv1d(H, H, 1), nn.ReLU(), nn.Conv1d(H, 2, 1))
        W.init(self)
    def forward(self, x):
        p = (x[:, :2] ** 2).sum(1)
        a = torch.sqrt(p + 1e-12)
        T_ = p.shape[1]; L = 2 * T_
        env = []
        for T in ENV_T:                                       # 창 안에서는 상태 1(평균)에서 시작하는 1차 IIR
            n = torch.arange(T_, device=p.device, dtype=p.dtype)
            h = (1 - math.exp(-1 / T)) * torch.exp(-n / T)
            env.append(math.sqrt(T / 2) * torch.fft.irfft(torch.fft.rfft(p - 1, L) * torch.fft.rfft(h, L), L)[:, :T_])
        f = [D.delay(v, q) for v in (x[:, 0], x[:, 1], a) for q in range(self.M + 1)] + env
        return self.net(torch.stack(f, 1)) + x[:, 2:]

def build(net, mac):
    if net == 'tcn':
        w = tcn_width(mac)
        return (lambda: LongTCN(w)), tcn_mac(w), w
    if net == 'mlpR':
        n_in = 3 * 13 + 3
        H = int(round((-(n_in + 2) + math.sqrt((n_in + 2) ** 2 + 4 * mac)) / 2))
        return (lambda: MLPR(H)), n_in * H + H * H + 2 * H, H
    M = int(net[3:]); H = W.mlp_width(M, mac)
    return (lambda: W.MLP(M, H)), W.mlp_mac(M, H), H

def train(make, n_sym, seed, name, ibo, coef, x_eval):
    torch.manual_seed(seed)
    ntr, nva = int(0.8 * n_sym), int(0.1 * n_sym)
    x = D.ofdm(ntr + nva, 1, 100000)[0]
    prep = lambda s: torch.tensor(np.concatenate([D.windows(s), D.windows(poly_apply(s, coef, 'mp45', name, ibo))], 1))
    X, V = prep(x[:ntr * 256]).to(D.DEV), prep(x[ntr * 256:]).to(D.DEV)
    net = make().to(D.DEV)
    opt = torch.optim.Adam(net.parameters(), LR, eps=1e-7)
    loss = lambda b: (((pa_ch(D.limit_ch(net(b), name, ibo), name, ibo) - b[:, :2])[:, :, D.CTX:]) ** 2).sum(1).mean()
    n_up, k, best, bw = len(X) // BATCH * D.EPOCHS, 0, np.inf, None
    for _ in range(D.EPOCHS):
        p = torch.randperm(len(X), device=D.DEV)
        for i in range(0, len(X) - BATCH + 1, BATCH):
            k += 1
            opt.param_groups[0]['lr'] = LR * min(1, k / WARM) * 0.5 * (1 + math.cos(math.pi * k / n_up))
            opt.zero_grad()
            loss(X[p[i:i + BATCH]]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            v = sum(loss(b).item() * len(b) for b in V.split(64)) / len(V)
        if v < best:
            best, bw = v, {a: q.clone() for a, q in net.state_dict().items()}
    net.load_state_dict(bw)
    out, big = [], D.HOP * 800
    with torch.no_grad():
        for a in range(0, x_eval.size, big):
            lo = max(0, a - D.HOP * 2)
            seg = x_eval[lo:a + big]
            Z = torch.cat([D.limit_ch(net(b.to(D.DEV)), name, ibo)[:, :, D.CTX:].cpu() for b in prep(seg).split(128)])
            Z = Z.transpose(1, 2).reshape(-1, 2).numpy()
            out.append((Z[:seg.size, 0] + 1j * Z[:seg.size, 1])[a - lo:])
    return np.concatenate(out), sum(q.numel() for q in net.parameters())

def reference(name, x_eval, tx, rms, n_sym, IBO, iters=1200):
    """DPD 구조 제약 없이 PA 입력을 직접 최적화했을 때의 지표 (추정값)"""
    x = x_eval[:n_sym * 256]
    ch = np.stack([x.real, x.imag], 0)                       # 배정밀도 (단정밀도에서는 수렴 전에 멈춤)
    t = torch.tensor(ch, device=D.DEV)[None]
    def fun(v):
        v = torch.tensor(v.reshape(1, 2, -1), device=D.DEV, requires_grad=True)
        l = ((pa_ch(D.limit_ch(v, name, IBO), name, IBO) - t) ** 2).sum()
        l.backward()
        return l.item(), v.grad.cpu().numpy().astype(float).reshape(-1)
    v = minimize(fun, ch.reshape(-1), jac=True, method='L-BFGS-B',
                 options=dict(maxiter=iters, maxfun=2 * iters, ftol=1e-9, gtol=1e-9)).x.reshape(2, -1)
    return D.limit_np(v[0] + 1j * v[1], name, IBO), x, tx.reshape(64, -1)[:, :n_sym].reshape(-1)

def main():
    runs = os.path.join(D.MODEL_DIR, 'long_memory_runs.csv')
    rows = pd.read_csv(runs).to_dict('records') if os.path.exists(runs) else []
    key  = lambda *k: tuple(str(v) for v in k)
    tail = (D.EPOCHS, D.EVAL_SYM, FRAC)
    done = {key(r['pa'], r['model'], int(r['budget']), int(r['seed']), int(r['epochs']), int(r['eval_sym']), float(r['fraction'])) for r in rows}
    todo = lambda *k: key(*k, *tail) not in done
    n_sym = int(round(FRAC * 100000))
    x_eval, tx, rms = D.ofdm(D.EVAL_SYM, 2)
    x_tr = D.ofdm(int(0.8 * n_sym), 1, 100000)[0]
    print(f"장치 {D.DEV}, 학습 {n_sym} 심볼, 평가 {D.EVAL_SYM} 심볼")
    def save(name, IBO, model, budget, seed, r, mac, npar, t0, width=0):
        rows.append(dict(pa=name, ibo=IBO, model=model, budget=budget, seed=seed, epochs=D.EPOCHS, eval_sym=D.EVAL_SYM,
                         fraction=FRAC, mac=mac, params=npar, width=width, **r))
        pd.DataFrame(rows).to_csv(runs, index=False)
        print(f"  {name:5s} {model:6s} MAC {mac:6,d} seed {seed}: EVM {r['evm']:.3f} %, ACPR {r['acpr']:.2f} dB, "
              f"실제 IBO {r['ibo_act']:.2f} dB ({time.time() - t0:.0f} s)", flush=True)
    for name in CASES:
        coef, IBO = None, ibo_of(name)
        if todo(name, 'none', 0, 0):
            save(name, IBO, 'none', 0, 0, D.metrics(x_eval, x_eval, tx, rms, name, IBO), 0, 0, time.time())
        if REF and todo(name, 'ref', 0, 0):
            t0 = time.time()
            z, x_, tx_ = reference(name, x_eval, tx, rms, REF, IBO)
            save(name, IBO, 'ref', 0, 0, D.metrics(z, x_, tx_, rms, name, IBO), 0, 0, t0)
        for p in POLYS:
            if todo(name, p, 0, 0):
                t0 = time.time()
                c = D.poly_fit(x_tr, name, IBO, p)
                coef = c if p == 'mp45' else coef
                save(name, IBO, p, 0, 0, D.metrics(poly_apply(x_eval, c, p, name, IBO), x_eval, tx, rms, name, IBO), 4 * c.size, 2 * c.size, t0)
        for m in MACS:
            for net in NETS:
                make, mac, width = build(net, m)
                for s in SEEDS:
                    if not todo(name, net, m, s):
                        continue
                    t0 = time.time()
                    if coef is None:
                        coef = D.poly_fit(x_tr, name, IBO, 'mp45')
                    z, npar = train(make, n_sym, s, name, IBO, coef, x_eval)
                    save(name, IBO, net, m, s, D.metrics(z, x_eval, tx, rms, name, IBO), mac + 180, npar + 90, t0, width)
    d = pd.DataFrame(rows)
    d = d[(d.epochs == D.EPOCHS) & (d.eval_sym == D.EVAL_SYM) & (d.fraction == FRAC)]
    s = d.groupby(['pa', 'budget', 'model']).agg(n=('evm', 'size'), width=('width', 'first'), mac=('mac', 'first'), params=('params', 'first'),
        evm_mean=('evm', 'mean'), evm_std=('evm', 'std'), acpr_mean=('acpr', 'mean'), ibo_act_mean=('ibo_act', 'mean')).reset_index()
    s.to_csv(os.path.join(D.MODEL_DIR, 'long_memory_summary.csv'), index=False)
    print('\n' + s.to_string(index=False, float_format=lambda v: f'{v:.4g}'))

if __name__ == '__main__':
    main()
