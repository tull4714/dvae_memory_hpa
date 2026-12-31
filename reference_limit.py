"""
참고 한계: DPD 구조 제약 없이 PA 입력 z 자체를 최적화했을 때의 EVM (dpd_hard_pa_lim.py와 같은 폴더에서 실행)

  z* = argmin mean|x - PA(limit(z))|^2,  평가 신호(seed 2) 앞 N_SYM 심볼, L-BFGS
출력 진폭 상한과 손실은 모든 DPD와 같다. 유한 반복의 수치 해라서 엄밀한 하한이 아니라 '도달 가능한 수준'의 추정값이다.
결과: reference_limit.csv
사용법: %run /content/drive/MyDrive/NonlinearMemory/MP-DPD+TCN/reference_limit.py
"""
import os
import sys
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dpd_hard_pa_lim as D

N_SYM, ITERS = int(os.environ.get('REF_SYM', '1000')), int(os.environ.get('REF_ITERS', '1500'))
x, tx, rms = D.ofdm(N_SYM, 2)
rows = []
for name, ibo in [('gan', 10.0), ('whl', 10.0), ('doh', 10.0), ('mp', 8.0)]:
    t = torch.tensor(D.to_ch(x), device=D.DEV)[None]
    def fun(v):
        v = torch.tensor(v.astype(np.float32).reshape(1, 2, -1), device=D.DEV, requires_grad=True)
        l = ((D.pa_ch(D.limit_ch(v, name, ibo), name, ibo) - t) ** 2).sum()
        l.backward()
        return l.item(), v.grad.cpu().numpy().astype(float).reshape(-1)
    v = minimize(fun, D.to_ch(x).reshape(-1).astype(float), jac=True, method='L-BFGS-B',
                 options=dict(maxiter=ITERS, maxfun=2 * ITERS, ftol=1e-10, gtol=1e-9)).x.reshape(2, -1)
    r = D.metrics(D.limit_np(v[0] + 1j * v[1], name, ibo), x, tx, rms, name, ibo)
    rows.append(dict(pa=name, ibo=ibo, n_sym=N_SYM, **r))
    print(f"{name}: EVM {r['evm']:.3f} %, NMSE {r['nmse_db']:.2f} dB, ACPR {r['acpr']:.2f} dB, 실제 IBO {r['ibo_act']:.2f} dB", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(D.MODEL_DIR, 'reference_limit.csv'), index=False)
