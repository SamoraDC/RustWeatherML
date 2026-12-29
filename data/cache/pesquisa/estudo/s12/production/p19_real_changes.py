"""Did real version changes happen inside the archive, and what did they cost? For every model and station: daily deviation from the median of the other models; jump at day D = |mean of the next 21 days - mean of the 21 days before|, median over 541 stations.
A change of season moves it slowly; a new version makes a peak on one day. Then: the gain of the new model over the trees in the 30 days before and after each peak (saved forecasts)."""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
import datetime as dt
t0 = time.time(); J, U, F, cell, phase = pool_stations(); T = np.load(f'{A.R}/explora_pool/Z_T.npy', mmap_mode='r'); day = np.full((len(U), DAYS, 7), np.nan, np.float32)
for i, u in enumerate(U): x = np.asarray(T[u, ::3], np.float32); med = np.nanmedian(x[:, :6], 1, keepdims=True); day[i] = np.nanmean((x - med).reshape(DAYS, 8, 7), 1)
W = 21; ok = np.isfinite(day); cs = np.cumsum(np.pad(np.where(ok, day, 0), ((0, 0), (1, 0), (0, 0))), 1); cn = np.cumsum(np.pad(ok, ((0, 0), (1, 0), (0, 0))), 1); D_ = np.arange(W, DAYS - W); mean = lambda a, b: (cs[:, b] - cs[:, a]) / np.maximum(cn[:, b] - cn[:, a], 1); n = lambda a, b: cn[:, b] - cn[:, a]
jump = mean(D_, D_ + W) - mean(D_ - W, D_); jump[(n(D_, D_ + W) < 15) | (n(D_ - W, D_) < 15)] = np.nan; size = np.nanmedian(np.abs(jump), 0); shift = np.nanmedian(jump, 0); date = lambda d: (dt.date(2024, 2, 1) + dt.timedelta(days=int(d))).isoformat(); print(f'{time.time() - t0:.0f}s'); peaks = []
for m in range(7):
    s = size[:, m]
    if np.isfinite(s).sum() < 60: print(A.M7[m], 'too short'); continue
    typical = np.nanmedian(s); o = np.argsort(-np.nan_to_num(s)); got = []
    for q in o:
        if all(abs(q - g) > 30 for g in got): got.append(q)
        if len(got) == 3: break
    print(f'{A.M7[m]:28} typical jump {typical:.3f} C; largest: ' + '; '.join(f'{date(D_[q])} {s[q]:.3f} (median sign {shift[q, m]:+.3f}, stations above 0.5 C {100 * np.nanmean(np.abs(jump[:, q, m]) > .5):.0f} %)' for q in got)); peaks += [(m, int(D_[q]), float(s[q]), float(typical)) for q in got if s[q] > 1.7 * typical]
print('peaks above 1.7 x typical:', [(A.M7[m], date(d), round(s, 2)) for m, d, s, _ in peaks])
p = np.load('s8/p_cru_temp_longo_s1.npz'); Y = p['Y']; M = p['M']; new = np.where(M, np.abs(Y - p['P'][..., 0]) * p['ey'], np.nan); base = np.where(M, np.abs(Y) * p['ey'], np.nan); np.savez(f'{CACHE}/jumps.npz', size=size, shift=shift, days=D_)
for m, d, s, _ in peaks:
    if d < DAY2 + 30 or d > DAYS - 30: continue
    r = lambda a, b: (np.nanmean(new[:, a:b]), np.nanmean(base[:, a:b])); q = [r(d - 30, d), r(d, d + 7), r(d + 7, d + 30)]; print(f'{A.M7[m]} {date(d)}: new / base MAE in the 30 days before {q[0][0] / q[0][1]:.3f}, days 0-7 after {q[1][0] / q[1][1]:.3f}, days 7-30 after {q[2][0] / q[2][1]:.3f}')
print(f'{time.time() - t0:.0f}s cpu {time.process_time():.0f}s')
