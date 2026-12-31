"""
실측 GaN PA의 DPD 학습 (2단계). weblab_dpd('ilc')가 찾은 PA 입력을 정답으로 여러 DPD를 학습한다.

입력: weblab_dpd_data/train.mat  (학습 신호 u, ILC 정답 s, 시험 신호 u_test)
출력: weblab_dpd_data/waves/w_<모델>.mat  (시험 신호에 DPD를 적용한 파형. PC의 같은 폴더로 옮겨 측정)
      weblab_dpd_data/dpd_train_runs.csv   (검증 구간에서 정답과의 NMSE)
모델 (1단계와 같은 정의, 같은 학습 방법)
  mp, gmp, gmpR, gmpX          : 다항식
  mlp16, tcn30 등              : mp + 신경망. mp는 고정. 이름 뒤 3k, 10k는 mp를 포함한 MAC, s1~s3은 seed
  공통 등화기(65탭)의 계산량은 모든 모델에 똑같이 더해지므로 표에서 뺐다.
시험 신호는 학습에 전혀 쓰지 않는다. 가중치는 학습 신호 안의 검증 구간(마지막 15 %)으로 고른다.

필요한 파일 (같은 폴더): weblab_pa_model.py
사용법: %run "/content/drive/MyDrive/NonlinearMemory/MP-DPD+TCN/weblab_dpd_train.py"      (끊기면 다시 실행)
출력 단계: 기본은 1(24.8 dBm, weblab_dpd_data). os.environ['DPD_LEVEL'] = '2'이면 weblab_dpd_data2 폴더(26.2 dBm)를 쓴다.
환경 변수: DPD_NETS(mlp16,tcn30) DPD_POLYS(mp,gmp,gmpR,gmpX) DPD_MACS(3000,10000) DPD_SEEDS(1,2,3) DPD_EPOCHS(100)
"""
import os
import sys
import math
import time
import hashlib
import numpy as np
import pandas as pd
import scipy.io as sio
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.modules.pop('weblab_pa_model', None)
import weblab_pa_model as M

LEVEL  = os.environ.get('DPD_LEVEL', '1')
if LEVEL not in ('1', '2'):
    raise ValueError("DPD_LEVEL은 '1' 또는 '2'입니다.")
SUB    = 'weblab_dpd_data' + ('' if LEVEL == '1' else LEVEL)
DIR    = os.environ.get('DPD_DIR', os.path.join(M.MODEL_DIR, SUB))
NETS   = M._env('DPD_NETS', 'mlp16,tcn30')
POLYS  = M._env('DPD_POLYS', 'mp,gmp,gmpR,gmpX')
MACS   = [int(v) for v in M._env('DPD_MACS', '3000,10000')]
SEEDS  = [int(v) for v in M._env('DPD_SEEDS', '1,2,3')]
EPOCHS = int(os.environ.get('DPD_EPOCHS', '100'))
DEV    = M.DEV

class Poly(M.Poly):
    """M.Poly와 같지만, 시험 신호에는 학습 신호에서 구한 상태의 평균·표준편차와 선형 응답을 쓴다"""
    def __init__(self, x, y, sp, ref=None):
        super().__init__(x, y, sp)
        self.ref = ref
    def states(self):
        if self.st is None:
            r = self.ref
            c = r.lin if r else self.fit('lin')[0].cpu().numpy()
            h = np.zeros(self.N, complex)
            h[np.arange(-16, 49) % self.N] = c
            u = np.fft.ifft(np.fft.fft(self.xn) * np.fft.fft(h))
            g = r.g if r else np.sqrt(np.mean(np.abs(u) ** 2))
            u /= g
            e = [f(a, T) for a in (np.abs(self.xn), np.abs(u)) for T in (8, 32) for f in (M.avg_state, M.peak_state)]
            q = r.stat if r else [(v.mean(), v.std()) for v in e]
            self.lin, self.g, self.stat = c, g, q
            self.st = [torch.tensor((v - m) / s, device=DEV) for v, (m, s) in zip(e, q)]
            self.u = torch.tensor(u, device=DEV, dtype=M.C128)
        return self.st

def features(x, base):
    ch = lambda v: np.stack([v.real, v.imag, np.abs(v)])
    return np.concatenate([ch(np.roll(x, -M.LOOK)), ch(np.roll(base, -M.LOOK))])

def train(name, mac, seed, x, y, base, sp, x2, base2):
    """1단계 train()과 같은 학습. 검증 NMSE와 시험 신호의 DPD 출력을 돌려준다"""
    torch.manual_seed(seed)
    f = features(x, base)
    mu, sd = f.mean(1, keepdims=True), f.std(1, keepdims=True)
    inp = torch.tensor((f - mu) / sd, dtype=torch.float32, device=DEV)
    r = y - base
    s = np.sqrt(np.mean(np.abs(r[slice(*sp[0])]) ** 2))
    tgt = torch.tensor(np.stack([r.real, r.imag]) / s, dtype=torch.float32, device=DEV)
    make, w, cost = M.build(name, mac)
    net = make(w).to(DEV)
    M.init(net)
    opt = torch.optim.Adam(net.parameters(), M.LR, eps=1e-7)
    win = torch.arange(M.CTX + M.HOP, device=DEV)
    def loss(st):
        i = st[:, None] - M.CTX + win[None]
        return ((net(inp[:, i].transpose(0, 1))[:, :, M.CTX:] - tgt[:, i[:, M.CTX:]].transpose(0, 1)) ** 2).sum(1).mean()
    n_tr = (sp[0][1] - sp[0][0]) // M.HOP - 1
    va = torch.arange(sp[1][0], sp[1][1] - M.HOP, M.HOP, device=DEV)
    n_up, k, best, bw = n_tr // M.BATCH * EPOCHS, 0, np.inf, None
    for _ in range(EPOCHS):
        off = int(torch.randint(M.HOP, (1,)))
        st = sp[0][0] + off + M.HOP * torch.randperm(n_tr, device=DEV)
        for j in range(0, n_tr - M.BATCH + 1, M.BATCH):
            k += 1
            opt.param_groups[0]['lr'] = M.LR * min(1, k / M.WARM) * 0.5 * (1 + math.cos(math.pi * k / n_up))
            opt.zero_grad()
            loss(st[j:j + M.BATCH]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            v = sum(loss(b).item() * len(b) for b in va.split(32)) / len(va)
        if v < best:
            best, bw = v, {a: q.clone() for a, q in net.state_dict().items()}
    net.load_state_dict(bw)
    val = 10 * np.log10(best * s ** 2 / np.mean(np.abs(y[slice(*sp[1])]) ** 2))
    f2 = torch.tensor((features(x2, base2) - mu) / sd, dtype=torch.float32, device=DEV)
    out = []
    with torch.no_grad():
        for b in torch.arange(0, x2.size, M.HOP, device=DEV).split(32):
            i = (b[:, None] - M.CTX + win[None]) % x2.size
            out.append(net(f2[:, i].transpose(0, 1))[:, :, M.CTX:].transpose(1, 2).reshape(-1, 2).cpu())
    o = torch.cat(out).numpy()[:x2.size].astype(float)
    return base2 + s * (o[:, 0] + 1j * o[:, 1]), val, w, cost, sum(q.numel() for q in net.parameters())

def main():
    path = os.path.join(DIR, 'train.mat')
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path}이 없습니다. PC의 {SUB}/train.mat을 올려 주세요.")
    ident = hashlib.md5(open(path, 'rb').read()).hexdigest()[:10]      # train.mat이 바뀌면 다시 학습한다
    d = sio.loadmat(path, squeeze_me=True)
    rms = float(d['target_rms'])
    x, y, x2 = d['u'].astype(complex), d['s'].astype(complex) / rms, d['u_test'].astype(complex)
    N = x.size
    sp = ((M.GUARD, int(0.85 * N) - M.GUARD), (int(0.85 * N) + M.GUARD, N - M.GUARD))
    waves = os.path.join(DIR, 'waves')
    os.makedirs(waves, exist_ok=True)
    runs = os.path.join(DIR, 'dpd_train_runs.csv')
    rows = pd.read_csv(runs).to_dict('records') if os.path.exists(runs) else []
    rows = [r for r in rows if str(r['train_id']) == ident]
    wave = lambda n: os.path.join(waves, f'w_{n}.mat')
    done = lambda n, ep: os.path.exists(wave(n)) and any(r['model'] == n and int(r['epochs']) == ep for r in rows)
    print(f"출력 단계 {LEVEL} ({SUB}), 장치 {DEV}, {N:,}샘플, ILC가 도달한 NMSE {np.min(d['nmse']):.2f} dB")
    def save(name, s, val, mac, npar, ep, t0):
        rows[:] = [r for r in rows if r['model'] != name]
        tmp = wave(name) + '.tmp'
        with open(tmp, 'wb') as f:
            sio.savemat(f, {'s': (rms * s).astype(np.complex64)[:, None]}, do_compression=True)
        os.replace(tmp, wave(name))
        rows.append(dict(model=name, epochs=ep, mac=mac, params=npar, val_nmse=val, train_id=ident))
        pd.DataFrame(rows).to_csv(runs, index=False)
        print(f'  {name:14s} MAC {mac:6,d}: 정답과의 검증 NMSE {val:.2f} dB ({time.time() - t0:.0f} s)', flush=True)
    P = Poly(x, y, sp)
    Q = Poly(x2, x2, sp, ref=P)
    c, n_mp = P.fit('mp')
    base, base2 = (p.apply(c, 'mp').cpu().numpy() for p in (P, Q))
    va = torch.arange(*sp[1], device=DEV)
    for kind in POLYS:
        if done(kind, 0):
            continue
        t0 = time.time()
        c, n = P.fit(kind)
        v = (P.apply(c, kind, va) - P.y[va]).abs().pow(2).mean() / P.y[va].abs().pow(2).mean()
        save(kind, Q.apply(c, kind).cpu().numpy(), 10 * math.log10(v.item()), 4 * n, 2 * n, 0, t0)
    del P, Q
    for s in SEEDS:
        for m in MACS:
            for n in NETS:
                name = f'{n}_{m // 1000}k_s{s}'
                if done(name, EPOCHS):
                    continue
                t0 = time.time()
                z, val, w, mac, npar = train(n, m - 4 * n_mp, s, x, y, base, sp, x2, base2)
                save(name, z, val, mac + 4 * n_mp, npar + 2 * n_mp, EPOCHS, t0)
    print('\n' + pd.DataFrame(rows).sort_values('val_nmse').to_string(index=False, float_format=lambda v: f'{v:.2f}'))
    print(f'\n완료: {waves} 폴더의 w_*.mat {len(rows)}개를 PC의 {SUB}/waves 폴더로 옮긴 뒤 weblab_dpd(\'test\', {LEVEL})를 실행하세요.')

if __name__ == '__main__':
    main()
