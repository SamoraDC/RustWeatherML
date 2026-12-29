# Independent exact check of the recursion in Coverage.lean: band, identity, bound, and how close the bound can get.
import random
from fractions import Fraction as F
def run(eta, a, q0, d, score, T):
    q, m = [q0], []
    for t in range(T + d):
        m.append(1 if q[t] < score(t, q[t]) else 0)
        q.append(q[t] + (eta * (m[t - d] - a) if d <= t else 0))
    return q, m
random.seed(1); worst = F(0); n = 0
for _ in range(1500):
    d = random.randrange(0, 9); B = F(random.randrange(0, 40), 10); eta = F(random.randrange(1, 30), 10)
    a = F(random.randrange(1, 100), 100); q0 = B * F(random.randrange(0, 11), 10); T = random.choice([1, 2, 3, 5, 8, 20, 60])
    mode = random.randrange(4); r = [B * F(random.randrange(0, 11), 10) for _ in range(T + d)]
    score = [lambda t, q: r[t], lambda t, q: B, lambda t, q: F(0), lambda t, q: B if t % 7 < 4 else F(0)][mode]
    q, m = run(eta, a, q0, d, score, T)
    assert all(-(d + 1) * eta * a <= x <= B + (d + 1) * eta * (1 - a) for x in q)
    for k in range(1, T + 1):
        err = F(sum(m[:k]), k) - a
        assert err == (q[k + d] - q0) / (eta * k)
        bound = (B + (d + 1) * eta) / (eta * k); assert abs(err) <= bound; worst = max(worst, abs(err) / bound); n += 1
print('checked', n, 'pairs (run, T); largest error/bound', float(worst))
for d in (0, 3, 24):                                   # score = B all the time, size stopping just below B, small alpha
    a = F(1, 100); eta = F(1, 10); step = eta * (1 - a); B = 10 * step + F(1, 10**6)
    q, m = run(eta, a, F(0), d, lambda t, q: B, 60 + d)
    k = max(range(1, 61 + d), key=lambda k: (sum(m[:k]) - a * k)); err = F(sum(m[:k]), k) - a
    print('delay', d, 'T', k, 'error/bound', round(float(err * eta * k / (B + (d + 1) * eta)), 4), '| error/(bound without the delay term)', round(float(err * eta * k / (B + eta)), 3))
