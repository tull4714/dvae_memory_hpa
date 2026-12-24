"""
반복 학습 결과 모으기: vt-ae 폴더의 repeat_*.csv (전체 모드)와 repeat_evm_*.csv (요약 모드)를 읽는다.

  all_runs.csv       : 모든 학습 한 줄씩 (배치, 데이터 비율, 목표 이득 G, 모델, seed, EVM, 출력 이득 ...)
  summary_repeat.csv : 조건(배치, 데이터 비율, 목표 이득)·모델별 평균, 표준편차, 학습 횟수
  equal_gain.csv     : 실험 3 — 같은 출력 이득에서의 EVM (모델마다 'EVM 대 출력 이득' 직선을 맞춰 비교)

같은 조건이 두 파일에 모두 있으면 전체 모드 결과(penalty 포함)를 쓴다.
ablation 평가(repeat_evm_<조건>_abl.csv)처럼 같은 학습이 여러 파일에 있으면 한 번만 센다.
PA 모델은 pa_model 열('mp' = 메모리 다항식, 'wh' = Wiener–Hammerstein)로 구분한다.
평가 지표: evm, gain, acpr(나쁜 쪽 인접 채널), ibo_act(실제 IBO), clip(포화 비율) — 있는 열만 요약한다.
equal_gain.csv에는 직선 맞춤의 R²와 학습 횟수도 저장한다.

사용법 (Colab 셀):
    %run /content/drive/MyDrive/NonlinearMemory/vt-ae/collect_repeat.py
결과는 MATLAB의 plot_data_fraction.m (summary_repeat.csv)과 plot_gain_evm.m (all_runs.csv)이 읽는다.
"""
import os
import re
import glob
import numpy as np
import pandas as pd

BASE_DIR  = '/content/drive/MyDrive/NonlinearMemory'
MODEL_DIR = os.path.join(BASE_DIR, 'vt-ae')
G_DEFAULT = {5: 1.0, 7: 0.93, 9: 0.92}          # dvae_curriculum.G_TARGET_BY_ORDER와 같게

pat = re.compile(r'repeat_(evm_)?(?:pa(\d+)|(wh))_ibo([\d.]+)_b(\d+)_f([\d.eE+-]+)_(nocur|cur)(?:_g([\d.]+))?(.*)\.csv$')
frames = {}
for path in sorted(glob.glob(os.path.join(MODEL_DIR, 'repeat_*.csv'))):
    m = pat.search(os.path.basename(path))
    if not m:
        continue
    summary_only, pa, wh, ibo, batch, frac, cur, g, tail = m.groups()
    pa_model = 'wh' if wh else 'mp'
    pa = 5 if wh else int(pa)                   # Wiener–Hammerstein PA는 목표 이득 기본값이 5차와 같음
    g_target = float(g) if g else G_DEFAULT.get(pa, np.nan)
    key = (pa_model, pa, float(ibo), int(batch), float(frac), g_target, cur, tail)
    if key in frames and summary_only:          # 전체 모드 결과가 이미 있으면 요약 모드 결과는 무시
        continue
    df = pd.read_csv(path)
    df['pa_model'], df['pa'], df['ibo'], df['batch'], df['fraction'], df['g_target'] = key[:6]
    df['_full'] = 0 if summary_only else 1
    frames[key] = df

if not frames:
    raise SystemExit(f"repeat_*.csv가 없습니다: {MODEL_DIR}")

data = pd.concat(frames.values(), ignore_index=True)
data['seed'] = data['seed'].astype(str)
# 같은 학습(조건·모델·seed)이 여러 파일에 있으면 한 줄로 합침: 열마다 전체 모드 값을 우선하고,
# 한 파일에만 있는 열(예: ablation 평가에서 새로 계산한 ACPR)은 그 값을 씀
KEYS = ['pa_model', 'pa', 'ibo', 'batch', 'fraction', 'g_target', 'model', 'seed']
data = (data.sort_values('_full', ascending=False, kind='stable')
            .groupby(KEYS, sort=False, as_index=False).first()      # 열마다 처음 나오는 NaN 아닌 값
            .drop(columns='_full'))
front = ['pa_model', 'pa', 'ibo', 'batch', 'fraction', 'g_target', 'model', 'seed']
data = data[front + [c for c in data.columns if c not in front]]
data.to_csv(os.path.join(MODEL_DIR, 'all_runs.csv'), index=False)

# ---------------- 조건별 평균·표준편차 ----------------
metrics = [c for c in data.columns if c in ('evm', 'gain', 'acpr', 'acpr_lower', 'acpr_upper', 'ibo_act', 'clip')
           or c.startswith(('pen_', 'awgn_pen_', 'ber_'))]
rows = []
for (pm, pa, ibo, batch, frac, gt, model), grp in data.groupby(['pa_model', 'pa', 'ibo', 'batch', 'fraction', 'g_target', 'model'], sort=True):
    row = {'pa_model': pm, 'pa': pa, 'ibo': ibo, 'batch': batch, 'fraction': frac, 'g_target': gt, 'model': model, 'n': len(grp)}
    for c in metrics:
        v = grp[c].to_numpy(dtype=float)
        if np.all(np.isnan(v)):
            continue
        row[f'{c}_mean'] = np.nanmean(v)
        row[f'{c}_std'] = np.nanstd(v, ddof=1) if np.sum(~np.isnan(v)) > 1 else np.nan
    rows.append(row)
summary = pd.DataFrame(rows)
summary.to_csv(os.path.join(MODEL_DIR, 'summary_repeat.csv'), index=False)

pd.set_option('display.width', 220)
show = ['pa_model', 'batch', 'fraction', 'g_target', 'model', 'n', 'evm_mean', 'evm_std', 'gain_mean', 'gain_std',
        'acpr_mean', 'ibo_act_mean', 'clip_mean']
show += [c for c in summary.columns if c.startswith('pen_') and c.endswith('_mean')]
print(summary[[c for c in show if c in summary.columns]].to_string(index=False, float_format=lambda x: f"{x:.4g}"))

print("\nEVM 차이 (각 모델 - VT-AE 기준선 'vtae', 같은 PA·목표 이득, 평균 기준)")
for (pm, batch, frac, gt), grp in summary.groupby(['pa_model', 'batch', 'fraction', 'g_target']):
    v = grp.loc[grp.model == 'vtae']
    if not len(v):
        continue
    ve = float(v.evm_mean.iloc[0])
    for _, o in grp.loc[grp.model != 'vtae'].iterrows():
        print(f"  PA {pm}, 배치 {batch:4d}, 데이터 {frac:6g}, G {gt:g}: vtae - {o.model}: {ve - o.evm_mean:+.3f} %p "
              f"({100 * (ve / o.evm_mean - 1):+.1f} %), 출력 이득 {float(v.gain_mean.iloc[0]):.3f} 대 {o.gain_mean:.3f}")

# ---------------- 실험 3: 같은 출력 이득에서의 EVM ----------------
# 조건(배치, 데이터 비율)마다 모델별로 모든 학습(목표 이득 여러 개)에 'EVM = a + b·출력 이득' 직선을 맞추고,
# 두 모델의 출력 이득 범위가 겹치는 구간의 세 점(아래, 가운데, 위)에서 EVM을 비교한다.
eq_rows = []
for (pm, batch, frac), grp in data.groupby(['pa_model', 'batch', 'fraction']):
    if grp['g_target'].nunique() < 2:
        continue                                  # 목표 이득을 하나만 쓴 조건은 건너뜀
    fits, ranges, r2, nfit = {}, {}, {}, {}
    for model in ('vtae', 'transformer_conv'):
        r = grp[grp.model == model]
        if len(r) < 3 or r['gain'].std() < 1e-4:
            break
        fits[model] = np.polyfit(r['gain'], r['evm'], 1)
        ranges[model] = (r['gain'].min(), r['gain'].max())
        resid = r['evm'] - np.polyval(fits[model], r['gain'])
        r2[model] = 1 - np.sum(resid ** 2) / np.sum((r['evm'] - r['evm'].mean()) ** 2)   # 결정계수 R²
        nfit[model] = len(r)
    if len(fits) < 2:
        continue
    lo = max(ranges['vtae'][0], ranges['transformer_conv'][0])
    hi = min(ranges['vtae'][1], ranges['transformer_conv'][1])
    if lo >= hi:
        print(f"\n배치 {batch}, 데이터 {frac:g}: 두 모델의 출력 이득 범위가 겹치지 않음 "
              f"(VT-AE {ranges['vtae'][0]:.3f}–{ranges['vtae'][1]:.3f}, "
              f"Transformer {ranges['transformer_conv'][0]:.3f}–{ranges['transformer_conv'][1]:.3f}) → G_LIST를 넓히세요")
        continue
    for gq in (lo, (lo + hi) / 2, hi):
        ve = np.polyval(fits['vtae'], gq)
        te = np.polyval(fits['transformer_conv'], gq)
        eq_rows.append({'pa_model': pm, 'batch': batch, 'fraction': frac, 'gain': gq, 'evm_vtae': ve, 'evm_transformer': te,
                        'diff_pp': ve - te, 'diff_pct': 100 * (ve / te - 1),
                        'r2_vtae': r2['vtae'], 'r2_transformer': r2['transformer_conv'],
                        'n_vtae': nfit['vtae'], 'n_transformer': nfit['transformer_conv'],
                        'slope_vtae': fits['vtae'][0], 'slope_transformer': fits['transformer_conv'][0]})
if eq_rows:
    eq = pd.DataFrame(eq_rows)
    eq.to_csv(os.path.join(MODEL_DIR, 'equal_gain.csv'), index=False)
    print("\n같은 출력 이득에서의 EVM (모델별 직선 맞춤, 두 모델 이득 범위가 겹치는 구간)")
    for _, r in eq.iterrows():
        print(f"  PA {r.pa_model}, 배치 {int(r.batch):4d}, 데이터 {r.fraction:6g}, 이득 {r.gain:.3f}: "
              f"VT-AE {r.evm_vtae:.3f} %, Transformer {r.evm_transformer:.3f} %, "
              f"차이 {r.diff_pp:+.3f} %p ({r.diff_pct:+.1f} %)  "
              f"[R² {r.r2_vtae:.3f} / {r.r2_transformer:.3f}, 학습 {int(r.n_vtae)} / {int(r.n_transformer)}회]")

print(f"\n저장: {os.path.join(MODEL_DIR, 'all_runs.csv')}, summary_repeat.csv" + (", equal_gain.csv" if eq_rows else ""))
