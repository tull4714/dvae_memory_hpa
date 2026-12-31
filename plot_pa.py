"""논문 Fig. 2: PA 모형 네 가지의 AM/AM 특성. dpd_long_memory.py와 같은 폴더에서 실행 → pa_amam.pdf"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dpd_long_memory as L
D = L.D

plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'mathtext.fontset': 'cm'})
x, _, _ = D.ofdm(60, 2)
fig, ax = plt.subplots(2, 2, figsize=(3.45, 3.0), sharex=True, sharey=True)
for a, (n, ibo, t) in zip(ax.flat, [('pk64', 10., '(a) PEAK-64'), ('whl', 10., '(b) WH-L'), ('doh', 10., '(c) Doherty'), ('mp', 8., '(d) MP')]):
    s = np.sqrt(10 ** (ibo / 10)) / D.A_SAT
    a.plot(np.abs(x) / s, np.abs(D.pa_np(x, n, ibo)) / s, '.', ms=1, color='#2a6fbb', rasterized=True)
    a.plot([0, .8], [0, .8], 'k--', lw=.8)
    a.axvline(D.A_SAT, color='gray', lw=.6, ls=':')
    a.set(xlim=(0, .9), ylim=(0, .7)); a.grid(alpha=.3, lw=.4)
    a.text(.04, .92, t, transform=a.transAxes, va='top')
for a in ax[1]: a.set_xlabel('Input amplitude $|u|$')
for a in ax[:, 0]: a.set_ylabel('Output amplitude')
fig.tight_layout(pad=.4, w_pad=.6, h_pad=.6)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pa_amam.pdf'), dpi=300)
