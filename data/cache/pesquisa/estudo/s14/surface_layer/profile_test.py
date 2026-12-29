"""No study data: processor seconds of one add-on set at full size."""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import common as C, numpy as np, cProfile, pstats
rng = np.random.default_rng(0); n = 541; X = [rng.normal(size=(n, C.ND, 8)).astype(np.float32) for _ in range(4)]; r = rng.normal(size=(n, C.ND, 8)).astype(np.float32); M = rng.random((n, C.ND, 8)) > .1; sd = np.full_like(r, 1.4); F = [(np.setdiff1d(np.arange(n), np.arange(k, n, 5)), np.arange(k, n, 5)) for k in range(5)]; cell = np.arange(n) // 2
p = cProfile.Profile(timer=time.process_time); t = time.process_time(); p.enable(); C.addon(X, r, sd, M, F, cell); p.disable(); print('processor s', round(time.process_time() - t, 2)); pstats.Stats(p).sort_stats('cumtime').print_stats(14)
