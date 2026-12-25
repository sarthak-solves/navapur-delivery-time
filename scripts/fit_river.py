"""Find the hidden river and its bridges from the training delivery times.

Run from the repository folder:   python scripts/fit_river.py
Needs data/train.csv. Uses only numpy, pandas and scikit-learn.

Idea
1. Describe each delivery as: restaurant time + building time + road distance x pace (minutes per km).
2. Start from a rough line read off the map of slow short trips, with one bridge.
3. If a trip's two ends are on opposite sides of the line, it must go through a bridge.
4. Move the line and the bridges a little at a time. Keep a move only if delivery times are explained better.
"""
import glob, itertools
import numpy as np, pandas as pd
from sklearn.cluster import DBSCAN

df = pd.read_csv(glob.glob('**/train.csv', recursive=True)[0]); y = df.delivery_minutes.to_numpy(float)
test = pd.read_csv(glob.glob('**/test.csv', recursive=True)[0]); both = pd.concat([df, test], ignore_index=True)   # inputs only, for a stable centre

# --- places in km from the centre, with GPS noise averaged out
KM = 111.195; k = KM * np.cos(np.radians(both.restaurant_lat.mean())); ox, oy = both.restaurant_lon.mean() * k, both.restaurant_lat.mean() * KM
rest = np.c_[df.restaurant_lon * k - ox, df.restaurant_lat * KM - oy]; drop = np.c_[df.drop_lon * k - ox, df.drop_lat * KM - oy]
def clean(p, eps):
    g = DBSCAN(eps=eps, min_samples=1).fit_predict(p); return g, pd.DataFrame(p).groupby(g).transform('median').to_numpy()
rid, rest = clean(rest, .02); did, drop = clean(drop, .03)
rx, ry, dx, dy = *rest.T, *drop.T; straight = np.hypot(rx - dx, ry - dy)

# --- groups that travel at their own pace
s = df.order_time; C = s.str.endswith('Z')
hour = (s.str[11:13].astype(int) + np.where(C, 5.5, 0)) % 24 // 2      # partner C logs UTC
rider = pd.factorize(df.rider_vehicle + df.rider_age.fillna(-1).astype(str) + df.rider_rating.astype(str))[0]
hour = pd.factorize(hour)[0]

def road(line, bridges):
    side = lambda x, v: x > np.interp(v, Y, line)
    cross = side(rx, ry) != side(dx, dy); d = straight.copy(); bx = np.interp(bridges, Y, line)
    d[cross] = np.min([np.hypot(rx[cross] - u, ry[cross] - v) + np.hypot(dx[cross] - u, dy[cross] - v) for u, v in zip(bx, bridges)], 0)
    return d

def explain(d, rounds=12):
    """Alternate between restaurant time, building time and pace until they settle."""
    mean = lambda v, g, w, prior: np.bincount(g, v * w) / (np.bincount(g, w) + prior)
    fixed, pr, ph, base = np.zeros((2, len(y))), np.ones(len(y)), np.ones(len(y)), 5.
    w = 1 / np.clip(y, 15, 80)
    for _ in range(rounds):
        t = base * pr * ph * d
        for i, g in enumerate((rid, did)): fixed[i] = mean(y - t - fixed[1 - i], g, w, [.02, .15][i])[g]
        left = y - fixed.sum(0)
        base *= (left * t * w).sum() / (t * t * w).sum()
        for name, g in (('r', rider), ('h', hour)):
            q = base * pr * ph * d; q /= pr if name == 'r' else ph
            v = ((np.bincount(g, left * q * w) + 60) / (np.bincount(g, q * q * w) + 60))[g]
            if name == 'r': pr = v
            else: ph = v
    return fixed.sum(0), base * pr * ph

def error(line, bridges):                      # large misses are capped, so early "delivered" clicks cannot steer the line
    rough = .0004 * np.square(np.diff(line, 2)).sum()
    return np.mean(np.clip(np.abs(y - fixed - pace * road(line, bridges)) * weight, 0, 4) ** 2) + rough

# rough line read off the map of slow short trips (y = km north, x = km east)
Y = np.arange(-15, 15.1, 1.)
line = np.interp(Y, [-15, -11, -9, -7, -3, -1, 0, 2, 6, 7.5, 9, 11, 15], [1, 1.5, .5, -1, -1.1, -.6, .3, 1.8, 2, 1.2, 0, -.7, -.5]); bridges = [1.]
for step in range(10):
    if step == 5: Y2 = np.arange(-15, 15.1, .5); line = np.interp(Y2, Y, line); Y = Y2
    fixed, pace = explain(road(line, bridges)); now = fixed + pace * road(line, bridges); weight = 1 / np.sqrt(np.clip(now, 10, None))
    print(f'round {step}: error {error(line, bridges):.4f}  RMSE {np.sqrt(np.mean((y - now) ** 2)):.3f}  bridges at y = {np.round(sorted(bridges), 2)}', flush=True)
    if step < 5:                                # look for missing bridges, and try each bridge in every other place
        for q in np.arange(-14, 14.5, 1):
            if len(bridges) < 5 and error(line, bridges + [q]) < error(line, bridges) - .01: bridges.append(float(q))
        for i in range(len(bridges)):
            bridges = min([bridges[:i] + [float(q)] + bridges[i + 1:] for q in np.arange(-14, 14.5, .5)] + [bridges], key=lambda b: error(line, b))
    if step in (1, 3):                          # few orders near the edges: try many shapes there, not only small moves
        for far in ([10, 12, 14], [-10, -12, -14]):
            part = Y >= 10 if far[0] > 0 else Y <= -10; order = np.argsort(far)
            for shape in itertools.product(np.arange(-3, 3.1, 1), repeat=3):
                new = line.copy(); new[part] = np.interp(Y[part], np.array(far)[order], np.array(shape)[order])
                if error(new, bridges) < error(line, bridges): line = new
    for size in ([.6, .25] if step < 5 else [.2, .08]):
        for i in range(len(Y)):
            for sign in (-1, 1):
                for reach in (0, 1, 2):
                    new = line.copy()
                    for j in range(-reach, reach + 1):
                        if 0 <= i + j < len(Y): new[i + j] += sign * size * (1 - abs(j) / (reach + 1))
                    if error(new, bridges) < error(line, bridges): line = new
    for i in range(len(bridges)):
        for move in (-.5, -.2, -.05, .05, .2, .5):
            new = list(bridges); new[i] += move
            if error(line, new) < error(line, bridges): bridges = new
    for b in list(bridges):                     # drop bridges that explain nothing
        if len(bridges) > 1 and error(line, [q for q in bridges if q != b]) < error(line, bridges) + .01: bridges.remove(b)

print('\nBRIDGE_Y =', np.round(sorted(bridges), 2).tolist()); print('RIVER_X =', np.round(line, 2).tolist())
print('\nHow much worse is the fit if we change the finding?')
base = error(line, bridges); print(f'  as found            {base:.4f}'); print(f'  river moved 0.5 km  {error(line + .5, bridges):.4f}')
for b in bridges: print(f'  without bridge {b:5.1f} {error(line, [q for q in bridges if q != b]):.4f}')
none = straight; print(f'  no river at all     {np.mean(np.clip(np.abs(y - fixed - pace * none) * weight, 0, 4) ** 2):.4f}')
