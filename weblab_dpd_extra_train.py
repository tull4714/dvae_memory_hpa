"""
추가 비교용 DPD 학습: 은닉층 4개, 31샘플 창의 MLP (mlp30d4)를 TCN, 기존 MLP와 비교한다.

학습 (이미 만든 것은 건너뛰므로 보통 새로 학습하는 것은 18개)
  24.8 dBm : 10,000 MAC의 mlp16, mlp30d4, tcn30 (seed 1~5)                      -> 새 학습 5개
  26.2 dBm : 위와 같은 3종 + 3,000 MAC의 mlp16, tcn30 (seed 1~5)                -> 새 학습 13개
학습 방법은 weblab_dpd_train.py와 완전히 같다 (이 파일은 설정만 바꿔 그 스크립트를 실행한다).

필요한 파일 (같은 폴더): weblab_dpd_train.py, weblab_pa_model.py,
                         weblab_dpd_data/train.mat, weblab_dpd_data2/train.mat (지난 학습 때 올린 것)
사용법: %run "/content/drive/MyDrive/NonlinearMemory/MP-DPD+TCN/weblab_dpd_extra_train.py"      (끊기면 다시 실행)
결과: extra_waves.zip. PC의 'TIME Remote User' 폴더에 풀면 각 waves 폴더에 새 파형이 들어간다.
      그 다음 MATLAB에서 weblab_dpd('extra')와 weblab_dpd('extra', 2)를 실행한다.
"""
import os
import sys
import runpy
import hashlib
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.environ.get('WEB_DIR', '/content/drive/MyDrive/NonlinearMemory/MP-DPD+TCN')
# PC에서 측정에 쓴 train.mat의 지문. 다른 파일로 학습하면 비교가 되지 않는다
TRAIN_ID = {'1': 'ab94b4fa42', '2': '079a5dca97'}
JOBS = [('1', 'mlp16,mlp30d4,tcn30', '10000'), ('2', 'mlp16,mlp30d4,tcn30', '10000'), ('2', 'mlp16,tcn30', '3000')]
SEEDS = '1,2,3,4,5'
sub = lambda l: 'weblab_dpd_data' + ('' if l == '1' else l)

def main():
    for l, want in TRAIN_ID.items():
        p = os.path.join(ROOT, sub(l), 'train.mat')
        if not os.path.exists(p):
            raise FileNotFoundError(f'{p}이 없습니다. PC의 TIME Remote User/{sub(l)}/train.mat을 올려 주세요.')
        if hashlib.md5(open(p, 'rb').read()).hexdigest()[:10] != want and not os.environ.get('EXTRA_ANY'):
            raise ValueError(f'{p}이 측정에 쓴 파일과 다릅니다. PC의 TIME Remote User/{sub(l)}/train.mat을 다시 올려 주세요.')
    keep = {k: os.environ.get(k) for k in ('DPD_LEVEL', 'DPD_NETS', 'DPD_MACS', 'DPD_SEEDS', 'DPD_POLYS', 'DPD_DIR')}
    os.environ.pop('DPD_DIR', None)
    try:
        for l, nets, macs in JOBS:
            print(f"\n===== {'24.8' if l == '1' else '26.2'} dBm, {int(macs):,} MAC =====", flush=True)
            os.environ.update(DPD_LEVEL=l, DPD_NETS=nets, DPD_MACS=macs, DPD_SEEDS=SEEDS, DPD_POLYS='')
            runpy.run_path(os.path.join(HERE, 'weblab_dpd_train.py'), run_name='__main__')
    finally:                                  # 다음에 다른 스크립트를 실행할 때 설정이 남지 않게 한다
        for k, v in keep.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    new = [(l, f'mlp30d4_10k_s{s}') for l in '12' for s in range(1, 6)]
    new += [('2', f'{n}_{m}_s{s}') for n in ('mlp16', 'tcn30') for m in ('10k', '3k') for s in (4, 5)]
    out = os.path.join(ROOT, 'extra_waves.zip')
    with zipfile.ZipFile(out + '.tmp', 'w', zipfile.ZIP_STORED) as z:
        for l, n in new:
            z.write(os.path.join(ROOT, sub(l), 'waves', f'w_{n}.mat'), f'{sub(l)}/waves/w_{n}.mat')
    os.replace(out + '.tmp', out)
    print(f"\n완료: {out} (새 파형 {len(new)}개, {os.path.getsize(out) / 1e6:.0f} MB)")
    print("PC의 'TIME Remote User' 폴더에 푼 뒤 weblab_dpd('extra')와 weblab_dpd('extra', 2)를 실행하세요.")

if __name__ == '__main__':
    main()
