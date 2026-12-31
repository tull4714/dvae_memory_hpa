"""
크기를 줄인 MP-DPD+TCN과 MP-DPD+MLP(시간 지연 신경망)의 비교: 계산량(MAC/샘플) 대 EVM

- 두 하이브리드 모두 z = MP-DPD(x) + 신경망(x), MP 계수 고정, 마지막 층은 0에서 시작.
  학습 함수, 손실, 데이터, 출력 진폭 상한, 평가 신호는 dpd_hard_pa_lim.py의 것을 그대로 불러 쓴다.
- TCN(w): 논문 구조의 채널 수만 줄임 (w, w, 2w, 2w | w | 2w, w, w), 확장 1,2,4,8,1,2,4. w = 64가 논문 모델.
          실수 MAC/샘플 = 38 w^2 + 44 w
- DS-TCN(w): 같은 구조에서 커널 3 합성곱을 깊이별 분리 합성곱(채널별 커널 3 → 1x1)으로 바꿈. 같은 MAC에서 채널을 더 쓸 수 있다.
          실수 MAC/샘플 = 14 w^2 + 40 w + 42, w는 같은 단계의 TCN과 MAC이 같아지도록 정한다.
- MLP(M): 병렬 MP + 시간 지연 MLP 구조 (Silva et al., 2026 계열). 입력 = I, Q, |x|의 현재와 과거 M샘플,
          은닉층 2개(폭 H, ReLU). H는 같은 단계의 TCN과 MAC이 같아지도록 정한다.
          M = 12 (짧은 창), M = 46 (TCN과 같은 수용 영역). Silva 등의 논문을 그대로 재현한 것은 아니다
          (원 논문: 은닉층 구성·교차항 MP·동시 학습이 다름).
- 다항식: MP(계수 45), GMP(195), GMP-L(243, 과거 포락선 지연을 24샘플까지 늘림). 복소 계수 1개 = 실수 MAC 4회.
표의 MAC에는 MP 경로 180 MAC을 포함하고, 다항식 항·|x| 계산은 뺀다.

사용법 (Colab GPU, dpd_hard_pa_lim.py와 같은 폴더):
    %run /content/drive/MyDrive/NonlinearMemory/MP-DPD+TCN/dpd_size_sweep.py
끊기면 다시 실행하면 이어서 한다. 결과: size_sweep_runs.csv, size_sweep_summary.csv
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.modules.pop('dpd_hard_pa_lim', None)
import dpd_hard_pa_lim as D

_env   = lambda k, d: os.environ.get(k, d).split(',')
CASES  = [(c.split(':')[0], float(c.split(':')[1])) for c in _env('SWEEP_CASES', 'gan:10,whl:10')]
WIDTHS = [int(v) for v in _env('SWEEP_WIDTHS', '4,8,16,32,64')]
NETS   = _env('SWEEP_NETS', 'tcn,dstcn,mlp12,mlp46')
POLYS  = [p for p in _env('SWEEP_POLYS', 'mp45,gmp,gmpL') if p]
SEEDS  = [int(v) for v in _env('SWEEP_SEEDS', '1,2,3,4,5')]
FRAC   = float(os.environ.get('SWEEP_FRACTION', '0.02'))

tcn_mac = lambda w: 38 * w * w + 44 * w
def mlp_width(M, mac):
    """3(M+1)H + H^2 + 2H = mac 를 만족하는 H (반올림)"""
    b = 3 * (M + 1) + 2
    return max(1, int(round((-b + np.sqrt(b * b + 4 * mac)) / 2)))
mlp_mac = lambda M, H: 3 * (M + 1) * H + H * H + 2 * H

ds_mac = lambda w: 14 * w * w + 40 * w + 42
def ds_width(mac):
    return max(1, int(round((-40 + np.sqrt(1600 + 56 * (mac - 42))) / 28)))

class DSConv(nn.Module):
    def __init__(self, i, o, d):
        super().__init__()
        self.dw, self.pw, self.p = nn.Conv1d(i, i, 3, dilation=d, groups=i), nn.Conv1d(i, o, 1), 2 * d
    def forward(self, x):
        return D.F.relu(self.pw(self.dw(D.F.pad(x, (self.p, 0)))))

class SmallTCN(D.VTAE):
    def __init__(self, w, ds=False):
        super().__init__('vtae_hyb')
        C = DSConv if ds else D.CausalConv
        self.net = nn.Sequential(C(14, w, 1), C(w, w, 2), C(w, 2 * w, 4), C(2 * w, 2 * w, 8), nn.Conv1d(2 * w, w, 1),
                                 C(w, 2 * w, 1), C(2 * w, w, 2), C(w, w, 4), nn.Conv1d(w, 2, 1))
        init(self)

class MLP(nn.Module):
    def __init__(self, M, H):
        super().__init__()
        self.M = M
        self.net = nn.Sequential(nn.Conv1d(3, H, M + 1), nn.ReLU(), nn.Conv1d(H, H, 1), nn.ReLU(), nn.Conv1d(H, 2, 1))
        init(self)
    def forward(self, x):
        a = D.torch.sqrt((x[:, :2] ** 2).sum(1, keepdim=True) + 1e-12)
        h = D.F.pad(D.torch.cat([x[:, :2], a], 1), (self.M, 0))
        return self.net(h) + x[:, 2:]

def init(net):
    for m in net.modules():
        if isinstance(m, nn.Conv1d):
            if m.groups > 1:                      # 깊이별 합성곱: xavier는 채널 수만큼 작아지므로 채널별 분산을 1로 맞춤
                nn.init.normal_(m.weight, std=m.weight[0].numel() ** -0.5)
            else:
                nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    nn.init.zeros_(net.net[-1].weight)

_basis = D.basis
def basis(x, kind):
    """gmpL: 정렬 항(K 9, Q 8) + 과거 포락선 지연 1~24 (q 0~2, k 1, 2) + 앞선 포락선 항"""
    if kind != 'gmpL':
        return _basis(x, kind)
    A, d = np.abs(x), D.dly
    cols = [d(x, q) * np.abs(d(x, q)) ** k for q in range(9) for k in range(9)]
    cols += [d(x, q) * d(A, q + l) ** k for q in range(3) for l in range(1, 25) for k in (1, 2)]
    cols += [d(x, q) * d(A, q - l) ** k for q in range(1, 4) for l in range(1, q + 1) for k in (1, 2, 4)]
    return np.stack(cols, 1)
D.basis = basis

def main():
    runs = os.path.join(D.MODEL_DIR, 'size_sweep_runs.csv')
    rows = pd.read_csv(runs).to_dict('records') if os.path.exists(runs) else []
    key  = lambda *k: tuple(str(v) for v in k)
    done = {key(r['pa'], float(r['ibo']), r['model'], int(r['budget']), int(r['seed']), int(r['epochs']), int(r['eval_sym']), float(r['fraction'])) for r in rows}
    n_sym = int(round(FRAC * 100000))
    x_eval, tx, rms = D.ofdm(D.EVAL_SYM, 2)
    print(f"장치 {D.DEV}, 학습 {n_sym} 심볼, 평가 {D.EVAL_SYM} 심볼")
    def save(name, ibo, model, budget, seed, z, mac, npar, t0, **kw):
        r = D.metrics(z, x_eval, tx, rms, name, ibo)
        rows.append(dict(pa=name, ibo=ibo, model=model, budget=budget, seed=seed, epochs=D.EPOCHS, eval_sym=D.EVAL_SYM,
                         fraction=FRAC, mac=mac, params=npar, **kw, **r))
        pd.DataFrame(rows).to_csv(runs, index=False)
        print(f"  {name} {model:6s} MAC {mac:7,d} seed {seed}: EVM {r['evm']:.3f} %, ACPR {r['acpr']:.2f} dB, "
              f"실제 IBO {r['ibo_act']:.2f} dB ({time.time() - t0:.0f} s)", flush=True)
    for name, ibo in CASES:
        print(f"\n[{name}, IBO {ibo:g} dB]")
        x_tr, coef = D.ofdm(int(0.8 * n_sym), 1, 100000)[0], None
        todo = lambda m, b, s: key(name, ibo, m, b, s, D.EPOCHS, D.EVAL_SYM, FRAC) not in done
        for p in POLYS:
            if todo(p, 0, 0):
                t0 = time.time()
                c = D.poly_fit(x_tr, name, ibo, p)
                coef = c if p == 'mp45' else coef
                save(name, ibo, p, 0, 0, D.poly_apply(x_eval, c, p, name, ibo), 4 * c.size, 2 * c.size, t0, width=0)
        for w in WIDTHS:
            for net in NETS:
                if net == 'tcn':
                    make, mac, width = (lambda w=w: SmallTCN(w)), tcn_mac(w), w
                elif net == 'dstcn':
                    width = ds_width(tcn_mac(w))
                    make, mac = (lambda c=width: SmallTCN(c, True)), ds_mac(width)
                else:
                    M = int(net[3:]); H = mlp_width(M, tcn_mac(w))
                    make, mac, width = (lambda M=M, H=H: MLP(M, H)), mlp_mac(M, H), H
                for s in SEEDS:
                    if not todo(net, w, s):
                        continue
                    t0 = time.time()
                    if coef is None:
                        coef = D.poly_fit(x_tr, name, ibo, 'mp45')
                    D.VTAE, orig = (lambda kind: make()), D.VTAE              # 학습 함수가 만들 신경망만 바꿈
                    try:
                        z, npar = D.train_nn('vtae_hyb', n_sym, s, name, ibo, coef, x_eval)
                    finally:
                        D.VTAE = orig
                    save(name, ibo, net, w, s, z, mac + 180, npar + 90, t0, width=width)
    d = pd.DataFrame(rows)
    d = d[(d.epochs == D.EPOCHS) & (d.eval_sym == D.EVAL_SYM) & (d.fraction == FRAC)]
    s = d.groupby(['pa', 'ibo', 'budget', 'model']).agg(n=('evm', 'size'), width=('width', 'first'), mac=('mac', 'first'),
        params=('params', 'first'), evm_mean=('evm', 'mean'), evm_std=('evm', 'std'), evm_max=('evm', 'max'),
        acpr_mean=('acpr', 'mean'), ibo_act_mean=('ibo_act', 'mean')).reset_index()
    s.to_csv(os.path.join(D.MODEL_DIR, 'size_sweep_summary.csv'), index=False)
    print('\n' + s.to_string(index=False, float_format=lambda v: f'{v:.4g}'))

if __name__ == '__main__':
    main()
