import sys, numpy as np; sys.path.insert(0, '.'); import arnes as A
d = A.R + '/explora_ms/'
for n in ('T', 'RH', 'WS', 'WD', 'WG', 'CC'):
    x = np.load(d + n + '.npy', mmap_mode='r')[:, ::7, 0]; h = x.shape[1] // 2; print(n, 'finite, first year', np.isfinite(x[:, :h]).mean((0, 1)).round(2), 'second', np.isfinite(x[:, h:]).mean((0, 1)).round(2), 'median', np.nanmedian(x[:, h:], (0, 1)).round(1))
for n in ('I_ws', 'I_dew', 'I_cloud', 'I_wd'): x = np.load(A.R + f'/explora/{n}.npy', mmap_mode='r')[:, ::7, 0]; print(n, np.isfinite(x).mean().round(2), np.nanmedian(x).round(1))
