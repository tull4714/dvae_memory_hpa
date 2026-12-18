"""
반복 학습 실험 실행 (Colab)

  실험 1: 학습 예산 표 2·3행을 5회 반복
          (배치 128, 데이터 2 %, 100 epoch) / (배치 128, 데이터 100 %, 50 epoch)
          → 평가는 전체 모드 (EVM, |g|, Rician·AWGN penalty) → repeat_<조건>.csv
  실험 2: 데이터 비율 곡선 (배치 512, 100 epoch, 데이터 1, 2, 5, 20, 100 %), 조건마다 5회
          → 평가는 요약 모드 (EVM, |g|만) → repeat_evm_<조건>.csv
  실험 3: 같은 출력 이득에서 비교 — 목표 이득 G를 0.96, 0.98, 1.00, 1.02로 바꿔 학습
          (배치 512, 100 epoch, 데이터 1, 2, 5 %), 조건마다 5회
          → 요약 모드 평가 → repeat_evm_<조건>_g0.98.csv 등 (G = 1.00은 실험 2 결과를 그대로 씀)
          → collect_repeat.py가 '같은 이득에서의 EVM'을 계산하고, plot_gain_evm.m으로 그림

사용법 (Colab 셀):
    %run /content/drive/MyDrive/NonlinearMemory/vt-ae/run_experiments.py

- 아래 EXPERIMENT 값만 1 또는 2로 바꾼다.
- 조건마다 seed 없는 1회차 가중치가 이미 있으면 seed 2~5를, 없으면 seed 1~5를 학습한다.
- 마지막 epoch 체크포인트가 있는 학습은 건너뛴다. Colab 연결이 끊기면 같은 셀을 다시 실행하면 이어서 한다.
- 끝나면 collect_repeat.py로 모든 조건의 평균·표준편차 표(summary_repeat.csv)를 만든다.
"""
import os
import importlib.util
from IPython import get_ipython

EXPERIMENT = 3          # 1: 학습 예산 표 2·3행,  2: 데이터 비율 곡선,  3: 목표 이득 바꿔 학습
N_RUNS     = 5          # 조건마다 학습 횟수

BASE_DIR  = '/content/drive/MyDrive/NonlinearMemory'
MODEL_DIR = os.path.join(BASE_DIR, 'vt-ae')
TRAIN = {'vtae':             os.path.join(MODEL_DIR, 'IQ_Conv1D_DVAE_with_LSTM_v7.py'),
         'transformer_conv': os.path.join(MODEL_DIR, 'Transformer_DPD_conventional.py')}
EVAL  = os.path.join(MODEL_DIR, 'memory_hpa_autoencoder_v2.py')

G_LIST = (0.96, 0.98, 1.00, 1.02)   # 실험 3의 목표 이득 (VT-AE는 G = 1에서 출력 이득 약 0.98, Transformer는 약 0.99~1.0)

# (배치, 데이터 비율, epoch, 평가 모드, 목표 이득 G — None이면 기본값 1.0)
CONDITIONS = {
    1: [(128, 0.02, 100, 'full', None),
        (128, 1.0,   50, 'full', None)],
    2: [(512, f, 100, 'summary', None) for f in (0.01, 0.02, 0.05, 0.2, 1.0)],
    3: [(512, f, 100, 'summary', g) for f in (0.01, 0.02, 0.05) for g in G_LIST],
}[EXPERIMENT]

ip = get_ipython()
ENV_KEYS = ('EXP_BATCH_SIZE', 'EXP_DATA_FRACTION', 'EXP_EPOCHS', 'EXP_G_TARGET', 'EXP_SEED', 'EXP_SEEDS_EVAL', 'EVAL_SUMMARY')


def load_cfg():
    """현재 환경변수로 dvae_curriculum.py를 새로 읽는다 (체크포인트 이름 계산용)."""
    spec = importlib.util.spec_from_file_location('dvae_cfg_check', os.path.join(BASE_DIR, 'dvae_curriculum.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def finished(model_type, seed, epochs):
    """마지막 epoch 체크포인트가 있으면 그 학습은 끝난 것으로 본다."""
    if seed is None:
        os.environ.pop('EXP_SEED', None)
    else:
        os.environ['EXP_SEED'] = str(seed)
    mod = load_cfg()
    path = os.path.join(MODEL_DIR, f"{mod.ckpt_prefix(model_type)}_stage0_epoch{epochs}.weights.h5")
    return os.path.exists(path)


for batch, frac, epochs, mode, g_target in CONDITIONS:
    os.environ['EXP_BATCH_SIZE']    = str(batch)
    os.environ['EXP_DATA_FRACTION'] = str(frac)
    os.environ['EXP_EPOCHS']        = str(epochs)
    if g_target is None:
        os.environ.pop('EXP_G_TARGET', None)
    else:
        os.environ['EXP_G_TARGET'] = str(g_target)
    g_txt = '기본' if g_target is None else f"{g_target:g}"
    print(f"\n{'=' * 70}\n조건: 배치 {batch}, 데이터 {frac:g}, {epochs} epoch, 목표 이득 {g_txt}, 평가 {mode}\n{'=' * 70}")

    for mt, script in TRAIN.items():
        seeds = list(range(2, N_RUNS + 1)) if finished(mt, None, epochs) else list(range(1, N_RUNS + 1))
        for s in seeds:
            if finished(mt, s, epochs):
                print(f"[{mt}] seed {s}: 이미 학습됨, 건너뜀")
                continue
            os.environ['EXP_SEED'] = str(s)
            print(f"\n>>> [{mt}] seed {s} 학습 시작")
            ip.run_line_magic('run', script)

    # 평가: seed 없는 1회차와 seed 1~N을 모두 찾아 있는 것만 평가 (본 평가는 처음 찾은 seed)
    os.environ.pop('EXP_SEED', None)
    os.environ['EXP_SEEDS_EVAL'] = ','.join(['none'] + [str(s) for s in range(1, N_RUNS + 1)])
    if mode == 'summary':
        os.environ['EVAL_SUMMARY'] = '1'
    else:
        os.environ.pop('EVAL_SUMMARY', None)
    print(f"\n>>> 평가 ({mode})")
    ip.run_line_magic('run', EVAL)

for k in ENV_KEYS:                       # 다음 실행에 영향을 주지 않도록 모두 지움
    os.environ.pop(k, None)
print("\n모든 조건 완료. collect_repeat.py로 요약 표를 만드세요.")
