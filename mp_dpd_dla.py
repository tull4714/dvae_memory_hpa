"""
MP-DPD (메모리 다항식 전치왜곡기) 기준선 — '데이터가 적음 + PA가 다항식과 다름' 조건 시험

  z[n] = Σ_q Σ_k a_kq · x[n-q] · |x[n-q]|^(k-1)     (k = 1, 3, 5, ... 또는 1, 2, 3, ...; q = 0 ... Q)

계수 식별
  'ila' : 간접 학습 (indirect learning). PA 출력 y/G → PA 입력 z 의 후치역 모델을 LS로 맞춰 그대로 복사, N_ILA회 반복.
          목표 이득 G = 1에서는 포화 근처 표본 때문에 반복할수록 발산하기 쉬워(알려진 ILA 편향),
          학습 신호에서 |G·x − PA(z)|가 가장 작았던 반복의 계수를 쓴다 (평가 신호는 보지 않음)
  'ilc' : 반복 학습 제어 (iterative learning control) + LS. PA(u) = G·x 가 되는 이상적 입력 u*를
          학습 신호에서 직접 찾은 뒤 x → u* 를 LS로 맞춘다 (직접 학습에 가까운 방식)

  'dla' : 직접 학습 (direct learning). 'ilc' 계수에서 출발해 신경망 DPD와 같은 손실 mean|G·x − PA(z)|^2 을
          계수에 대해 직접 최소화 (미분 가능한 PA 모델 + L-BFGS). VT-AE/Transformer와 학습 방식까지 같은 비교.
          학습 샘플은 최대 N_DLA_MAX개만 쓴다 (계수가 수십 개라 그 이상은 결과가 바뀌지 않음)

DPD 출력은 진폭 U_MAX로 제한한다 (실제 DPD의 출력 클리핑). 다항식은 학습 신호보다 큰 진폭에서 값이 폭주하므로
제한이 없으면 드문 큰 피크에서 PA 입력 전력이 비정상적으로 커진다. MP PA에서는 U_MAX가 PA 제한기 진폭(A_SAT)과 같아
PA 출력은 바뀌지 않고, WH PA에서는 1.5·A_SAT (Rapp 비선형이 이미 포화된 영역)이다.

데이터·PA·평가는 VT-AE/Transformer와 같다
  - 학습: input_target_I/Q.csv의 앞부분 EXP_DATA_FRACTION 중 80 % (신경망 학습 파일과 같은 샘플), RMS 정규화
  - PA:   dvae_curriculum.polynomial_np — EXP_PA_MODEL='mp'(메모리 다항식 + 제한기) 또는 'wh'(Wiener–Hammerstein)
  - 평가: 독립 평가 신호 (seed 2, 100,000 OFDM 심볼), 이득 정규화 EVM, |g|, ACPR, 실제 IBO, 포화 비율
  - 목표 이득 G = dvae_curriculum.G_FIX (EXP_G_TARGET으로 바꿀 수 있음)

결과: vt-ae/mpdpd_dla_<PA>_ibo<IBO>.csv (데이터 비율 × (K, Q) × 식별 방식마다 한 줄).
summary_repeat.csv가 있으면 같은 PA·데이터 비율(배치 512)의 VT-AE·Transformer 평균 EVM을 옆에 출력한다.

사용법 (Colab 셀):
    import os
    os.environ['EXP_PA_MODEL'] = 'wh'          # 'mp'이면 논문의 메모리 다항식 PA
    %run /content/drive/MyDrive/NonlinearMemory/vt-ae/mp_dpd_dla.py
    os.environ.pop('EXP_PA_MODEL', None)

환경변수 (선택)
    MPDPD_FRACTIONS  : 데이터 비율 목록 (기본 '0.001,0.002,0.005,0.01,0.02')
    MPDPD_EVAL_BLOCK : 평가 OFDM 심볼 수 (기본 100000 = 신경망 평가와 같음, 빠른 확인은 20000)
"""
import os
import sys
import time
import shutil
import importlib.util
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.optimize import minimize

# ============================================================
# 경로·설정
# ============================================================
BASE_DIR  = '/content/drive/MyDrive/NonlinearMemory'
MODEL_DIR = os.path.join(BASE_DIR, 'vt-ae')

FRACTIONS = [float(v) for v in os.environ.get('MPDPD_FRACTIONS', '0.001,0.002,0.005,0.01,0.02').split(',')]
CONFIGS   = [(5, 2, False), (7, 4, True), (9, 4, True)]   # (최고 차수 K, 메모리 깊이 Q, 짝수 차수 포함)
METHODS   = ('ila', 'ilc', 'dla')
N_ILA     = 5          # 간접 학습 반복 횟수 (학습 NMSE가 가장 작은 반복을 선택)
N_ILC     = 30         # ILC 반복 횟수
MU_ILC    = 0.7        # ILC 학습률
N_DLA     = 300        # DLA L-BFGS 최대 반복
N_DLA_MAX = 409600     # DLA에 쓰는 최대 학습 샘플 수
RIDGE     = 1e-8       # LS 정규화 (Φ^H Φ 대각합 평균에 곱함)
EVAL_BLOCK = int(os.environ.get('MPDPD_EVAL_BLOCK', '100000'))

# dvae_curriculum.py를 파일 경로로 직접 로드
_pycache = os.path.join(BASE_DIR, '__pycache__')
if os.path.exists(_pycache):
    shutil.rmtree(_pycache)
for _key in list(sys.modules.keys()):
    if 'dvae_curriculum' in _key:
        del sys.modules[_key]
_spec = importlib.util.spec_from_file_location("dvae_curriculum", os.path.join(BASE_DIR, 'dvae_curriculum.py'))
_mod  = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
pa      = lambda z: _mod.polynomial_np(z, _mod.PA_IBO_DB, ref_power=1.0)   # 정규화 신호(평균 전력 1) 기준
G       = float(_mod.G_FIX)
PA_TAG  = (f"pa{_mod.PA_ORDER}" if _mod.PA_MODEL == 'mp' else 'wh') + f"_ibo{_mod.PA_IBO_DB:g}" + _mod.g_suffix()
U_MAX   = _mod.pa_input_scale(1.0) * _mod.A_SAT * (1.0 if _mod.PA_MODEL == 'mp' else 1.5)   # DPD 출력(ILC 입력) 진폭 상한
print(f"MP-DPD: PA {_mod.PA_MODEL} (IBO {_mod.PA_IBO_DB:g} dB, A_SAT {_mod.A_SAT:.3f}), 목표 이득 G {G:g}, "
      f"데이터 비율 {FRACTIONS}, 평가 {EVAL_BLOCK} 심볼")


# ============================================================
# 메모리 다항식 기저와 LS
# ============================================================
def mp_orders(K, even):
    return list(range(1, K + 1)) if even else list(range(1, K + 1, 2))

def mp_basis(x, K, Q, even):
    """(len(x), (Q+1)·차수 수) 기저 행렬. 앞쪽 지연 샘플은 0으로 채움"""
    cols = []
    for q in range(Q + 1):
        xd = x if q == 0 else np.concatenate([np.zeros(q, dtype=complex), x[:-q]])
        a = np.abs(xd)
        for k in mp_orders(K, even):
            cols.append(xd * a ** (k - 1))
    return np.stack(cols, axis=1)

def ls_fit(inp, target, K, Q, even, chunk=1 << 19):
    """target ≈ Φ(inp)·a 의 정규방정식을 나눠서 누적해 푼다 (긴 신호도 메모리 걱정 없음)"""
    n_c = (Q + 1) * len(mp_orders(K, even))
    A = np.zeros((n_c, n_c), dtype=complex)
    b = np.zeros(n_c, dtype=complex)
    for s in range(0, inp.size, chunk):
        lo = max(0, s - Q)
        P = mp_basis(inp[lo:s + chunk], K, Q, even)[s - lo:]
        A += P.conj().T @ P
        b += P.conj().T @ target[s:s + chunk]
    A += RIDGE * np.real(np.trace(A)) / n_c * np.eye(n_c)
    return np.linalg.solve(A, b)

def limit(u):
    mag = np.abs(u)
    return np.where(mag > U_MAX, u * (U_MAX / np.maximum(mag, 1e-12)), u)

def mp_apply(x, coef, K, Q, even, chunk=1 << 19):
    """MP-DPD 출력 (진폭 U_MAX로 제한)"""
    z = np.empty_like(x)
    for s in range(0, x.size, chunk):
        lo = max(0, s - Q)
        z[s:s + chunk] = mp_basis(x[lo:s + chunk], K, Q, even)[s - lo:] @ coef
    return limit(z)

def nmse_db(ref, est):
    return 10 * np.log10(np.sum(np.abs(est - ref) ** 2) / np.sum(np.abs(ref) ** 2))

def dla_refine(x, coef0, K, Q, even):
    """mean|G x − PA(limit(Φ a))|^2 을 a에 대해 L-BFGS로 최소화. 조건수를 줄이려고 Φ를 직교화한 좌표에서 푼다"""
    x = x[:N_DLA_MAX]
    P = mp_basis(x, K, Q, even)
    R = np.linalg.qr(P, mode='r') / np.sqrt(x.size)
    Ri = np.linalg.inv(R)
    P = tf.constant((P @ Ri).astype(np.complex64))
    tgt = tf.constant(np.stack([(G * x).real, (G * x).imag], -1).astype(np.float32))
    m = coef0.size

    @tf.function
    def loss_grad(v):
        with tf.GradientTape() as tape:
            tape.watch(v)
            z = tf.linalg.matvec(P, tf.complex(v[:m], v[m:]))
            z2 = tf.stack([tf.math.real(z), tf.math.imag(z)], -1)
            mag2 = tf.reduce_sum(z2 ** 2, -1, keepdims=True)
            z2 = z2 * tf.minimum(1.0, float(U_MAX) / tf.sqrt(mag2 + 1e-20))
            y = _mod.polynomial_tf(z2[None], _mod.PA_IBO_DB, ref_power=1.0)[0]
            loss = tf.reduce_mean(tf.reduce_sum((y - tgt) ** 2, -1))
        return loss, tape.gradient(loss, v)

    def fun(v):
        l, g = loss_grad(tf.constant(v.astype(np.float32)))
        return float(l), g.numpy().astype(float)

    b = R @ coef0
    r = minimize(fun, np.r_[b.real, b.imag], jac=True, method='L-BFGS-B',
                 options=dict(maxiter=N_DLA, maxfun=2 * N_DLA, ftol=1e-10, gtol=1e-9))
    return Ri @ (r.x[:m] + 1j * r.x[m:])

def identify(x, K, Q, even, method):
    """학습 신호 x(정규화, 평균 전력 1)로 MP-DPD 계수를 찾는다. 반환: (계수, 진단값)"""
    if method == 'ila':
        z, best = x.copy(), (np.inf, None, 0)
        for it in range(N_ILA):
            coef = ls_fit(pa(z) / G, z, K, Q, even)       # 후치역: y/G → z
            z = mp_apply(x, coef, K, Q, even)             # 복사해서 전치왜곡기로 사용
            e = nmse_db(G * x, pa(z))
            if e < best[0]:
                best = (e, coef, it + 1)
        return best[1], {'train_nmse_db': best[0], 'ila_iter': best[2]}
    if method == 'dla':
        coef = dla_refine(x, identify(x, K, Q, even, 'ilc')[0], K, Q, even)
        return coef, {'train_nmse_db': nmse_db(G * x, pa(mp_apply(x, coef, K, Q, even)))}
    # ILC: u ← u + μ (G x − PA(u)), 진폭은 U_MAX로 제한 (MP PA에서는 제한기 위의 입력이 쓸모없음)
    u = x.copy()
    for _ in range(N_ILC):
        u = limit(u + MU_ILC * (G * x - pa(u)))
    coef = ls_fit(x, u, K, Q, even)
    z = mp_apply(x, coef, K, Q, even)
    return coef, {'ilc_nmse_db': nmse_db(G * x, pa(u)),          # 이상적 입력 u*가 목표에 얼마나 가까운지
                  'fit_nmse_db': nmse_db(u, z),                  # MP 구조가 u*를 얼마나 잘 표현하는지 (구조 불일치)
                  'train_nmse_db': nmse_db(G * x, pa(z))}


# ============================================================
# 학습 데이터 (신경망 학습 파일과 같은 샘플: 앞부분 비율 중 80 %)
# ============================================================
seq_len = 64
I_all = pd.read_csv(os.path.join(BASE_DIR, 'input_target_I.csv'), header=None).to_numpy().reshape(-1, seq_len)
Q_all = pd.read_csv(os.path.join(BASE_DIR, 'input_target_Q.csv'), header=None).to_numpy().reshape(-1, seq_len)

def train_signal(frac):
    n_use = int(frac * I_all.shape[0]) if frac < 1.0 else I_all.shape[0]
    n_train = int(0.8 * n_use)
    x = (I_all[:n_train] + 1j * Q_all[:n_train]).reshape(-1)        # 연속 스트림
    return x / np.sqrt(np.mean(np.abs(x) ** 2)), n_train


# ============================================================
# 평가 신호 (memory_hpa_autoencoder_v2.py와 같은 생성 방식, seed 2)
# ============================================================
N, Fs, Fd, M = 64, 4, 1, 16
rng = np.random.RandomState(2)
rI, rQ = rng.rand(1, N * EVAL_BLOCK), rng.rand(1, N * EVAL_BLOCK)
b_sym = ((-2 * np.trunc(rI * 4) + 3) + 1j * (-2 * np.trunc(rQ * 4) + 3)) / np.sqrt(10.0)
sp = b_sym.reshape(N, -1)
Nfft = int(Fs / Fd * N)
x_eval = (N * Fs / Fd * np.fft.ifft(np.concatenate((sp[:N // 2], np.zeros((Nfft - N, sp.shape[1]), dtype=complex),
                                                    sp[N // 2:])), axis=0)).reshape(-1, order='F')
RMS_EVAL = np.sqrt(np.mean(np.abs(x_eval) ** 2))
x_eval = x_eval / RMS_EVAL                       # 평가 파일의 run_dpd와 같은 RMS 정규화 (DPD·PA는 정규화 신호로 계산)
tx_sym = b_sym.reshape(-1)
del rI, rQ, sp

def demod(y):
    f = np.fft.fft(((Fd / Fs) / N * y).reshape(Nfft, -1, order='F'), axis=0)
    return np.concatenate((f[:N // 2], f[Nfft - N // 2:])).reshape(-1)

def evaluate(z):
    y = RMS_EVAL * pa(z)                         # 원래 크기로 되돌려 복조 (= 평가 파일에서 ref_power = P_ref로 PA 통과)
    rx = demod(y)
    g = np.vdot(tx_sym, rx) / np.vdot(tx_sym, tx_sym)
    evm = np.sqrt(np.mean(np.abs(rx / g - tx_sym) ** 2) / np.mean(np.abs(tx_sym) ** 2)) * 100
    ac = _mod.acpr_db(y)
    dm = _mod.drive_metrics(z, 1.0)
    return {'evm': evm, 'gain': abs(g), 'acpr': ac[2], 'acpr_lower': ac[0], 'acpr_upper': ac[1],
            'ibo_act': dm['ibo_act'], 'clip': dm['clip']}


# ============================================================
# 실행
# ============================================================
rows = []
hpa = evaluate(x_eval)
print(f"\nHPA (DPD 없음): EVM {hpa['evm']:.3f} %, |g| {hpa['gain']:.4f}, ACPR {hpa['acpr']:.2f} dB")
rows.append({'fraction': 0.0, 'n_train_samples': 0, 'method': 'none', 'K': 0, 'Q': 0, 'even': False, 'n_coef': 0, **hpa})

for frac in FRACTIONS:
    x_tr, n_seq = train_signal(frac)
    print(f"\n데이터 비율 {frac:g}: 학습 {n_seq} 시퀀스 = {x_tr.size:,} 샘플 ({x_tr.size // Nfft:,} OFDM 심볼)")
    for K, Q, even in CONFIGS:
        for method in METHODS:
            t0 = time.time()
            coef, diag = identify(x_tr, K, Q, even, method)
            res = evaluate(mp_apply(x_eval, coef, K, Q, even))
            row = {'fraction': frac, 'n_train_samples': x_tr.size, 'method': method, 'K': K, 'Q': Q, 'even': even,
                   'n_coef': coef.size, **res, **diag}
            rows.append(row)
            print(f"  MP K={K} Q={Q}{' (짝수 포함)' if even else ''} {method}: 계수 {coef.size:2d}개, "
                  f"EVM {res['evm']:.3f} %, |g| {res['gain']:.4f}, ACPR {res['acpr']:.2f} dB, "
                  f"실제 IBO {res['ibo_act']:.2f} dB, 포화 {100 * res['clip']:.3f} %"
                  + (f", 구조 불일치 NMSE {diag['fit_nmse_db']:.1f} dB" if 'fit_nmse_db' in diag else "")
                  + (f", 반복 {diag['ila_iter']}회" if 'ila_iter' in diag else "")
                  + f"  ({time.time() - t0:.0f} s)")

df = pd.DataFrame(rows)
out_path = os.path.join(MODEL_DIR, f"mpdpd_dla_{PA_TAG}.csv")
df.to_csv(out_path, index=False)
print(f"\n저장: {out_path}")

# 데이터 비율별 최고 MP-DPD(학습 신호 NMSE로 선택, 평가 신호는 보지 않음)와 신경망 DPD 비교 (summary_repeat.csv가 있으면)
best = df[df.method != 'none'].sort_values('train_nmse_db').groupby('fraction', as_index=False).first()
nn = None
sum_path = os.path.join(MODEL_DIR, 'summary_repeat.csv')
if os.path.exists(sum_path):
    s = pd.read_csv(sum_path)
    if 'pa_model' not in s.columns:
        s['pa_model'] = 'mp'
    nn = s[(s.pa_model == _mod.PA_MODEL) & (s.batch == 512) & (np.abs(s.g_target - G) < 1e-9)]
print(f"\n데이터 비율별 비교 (PA {_mod.PA_MODEL}, 이득 정규화 EVM %; 신경망은 배치 512, 5회 평균)")
print(f"  {'비율':>7s} {'MP-DPD 최고':>28s} {'VT-AE':>8s} {'Transformer':>12s}")
for _, r in best.iterrows():
    v = t = np.nan
    if nn is not None:
        sel = nn[np.abs(nn.fraction - r.fraction) < 1e-12]
        v = sel.loc[sel.model == 'vtae', 'evm_mean'].mean()
        t = sel.loc[sel.model == 'transformer_conv', 'evm_mean'].mean()
    cfg = f"{r.evm:.3f} (K{int(r.K)} Q{int(r.Q)} {r.method})"
    print(f"  {r.fraction:7g} {cfg:>28s} {v:8.3f} {t:12.3f}")
