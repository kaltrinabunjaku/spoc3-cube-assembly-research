"""
Gërmim (excavation): riparim për "xhepat" e mbyllur.

Problemi: një qelizë bosh e synuar H me 4-5 fqinjë të zënë nuk arrihet më nga asnjë kub,
sepse rrotullimi kërkon qeliza bosh përreth. Riparimi i zakonshëm lëviz vetëm një kub në një kohë.

Gërmimi, për çdo xhep H:
  1. heq përkohësisht 1-2 kuba (zakonisht të saktë) rreth H dhe i çon në qeliza parkimi larg H,
  2. fut në H një kub të llojit të duhur,
  3. lë mbushjen greedy t'i kthejë kubat e hequr (ose të tjerë të të njëjtit lloj) në qelizat e liruara.
Pranohet vetëm nëse numri i kubave të saktë rritet; përndryshe gjendja rikthehet.

Përdorimi: python3 excavate.py ISS|JWST|Enterprise koha_s
Rruga e dosjes së ESA-s merret nga variabla SPOC3_DIR (p.sh. ../esa_reference).
"""
import os, sys, time, itertools
import numpy as np
from solver import Solver, articulation, NB6

R = os.environ.get("SPOC3_DIR", "SpOC3/Challenge 3 Programmable Cubes")
p, tl = sys.argv[1], float(sys.argv[2])
DEEP = len(sys.argv) > 3 and sys.argv[3] in ('deep', 'deeper')
DEEPER = len(sys.argv) > 3 and sys.argv[3] in ('deeper', 'tunnel')
TUNNEL = len(sys.argv) > 3 and sys.argv[3] == 'tunnel'
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 0
rng = np.random.default_rng(SEED)

s = Solver(p, R, slack=2, pocket_w=2.0, inside_pen=0, seed=0)
IN = os.environ.get('IN', f'{p}_x.npy')
OUT = os.environ.get('OUT')
x = np.load(IN)
for k in range(len(x) // 2):
    s.move_cube(int(x[2 * k]), int(x[2 * k + 1]))
print(f'start: C={s.nc}/{s.n} L={len(s.cmds)} f={s.fitness_of(s.nc, len(s.cmds)):.5f}', flush=True)


def path_to_cell(i, cell, maxd=60):
    """Rruga e kubit i deri te qeliza e caktuar (ose None)."""
    qt = s.bfs_from(i, maxd)
    if s.seen[cell] != s.stamp:
        return None
    q = s.queue4[:qt, :3]
    k = int(np.where((q[:, 0] == cell[0]) & (q[:, 1] == cell[1]) & (q[:, 2] == cell[2]))[0][0])
    return s.path_to(k)


def park(i, hole, maxd=40):
    """Çoje kubin i në një qelizë jo-synim, të paktën 3 qeliza larg xhepit."""
    qt = s.bfs_from(i, maxd)
    q = s.queue4[1:qt]
    if len(q) == 0:
        return False
    cells = q[:, :3]
    far = np.abs(cells - np.array(hole)).max(1) >= 3
    free = s.tgrid[cells[:, 0], cells[:, 1], cells[:, 2]] < 0
    idx = np.where(far & free)[0]
    if len(idx) == 0:
        return False
    k = int(idx[0] if SEED == 0 else idx[rng.integers(min(4, len(idx)))]) + 1   # një nga më të afërtit
    for cmd in s.path_to(k):
        s.move_cube(i, cmd)
    return True


def fill_hole(hole):
    """Fut në xhep një kub të llojit të duhur që nuk është në vend të saktë."""
    t = s.tgrid[hole]
    ap = articulation(s.pos, s.grid, s.n)
    cands = [i for i in range(s.n) if s.types[i] == t and not ap[i] and not s.correct(i)]
    cands.sort(key=lambda i: np.abs(s.pos[i] - np.array(hole)).sum())
    if DEEP:
        # edhe kuba te sakte te te njejtit lloj: vendi qe lene pas eshte zakonisht me i arritshem
        extra = [i for i in range(s.n) if s.types[i] == t and not ap[i] and s.correct(i)]
        extra.sort(key=lambda i: np.abs(s.pos[i] - np.array(hole)).sum())
        cands = cands[:20] + extra[:15]
    for i in cands[:(35 if DEEP else 12)]:
        path = path_to_cell(i, hole)
        if path is not None:
            for cmd in path:
                s.move_cube(i, cmd)
            return True
    return False


def tunnels(hole, maxlen=5):
    """Tunele nga xhepi drejt siperfaqes: vija te drejta (6 drejtime), edhe 2 qeliza te gjera.
    Qelizat renditen nga jashte drejt brenda (rendi i heqjes)."""
    out = []
    h = np.array(hole)
    for d in NB6:
        line = []
        for k in range(1, maxlen + 1):
            c = tuple(int(v) for v in h + k * d)
            if s.grid[c] < 0:
                break
            line.append(c)
        else:
            continue                      # nuk del ne hapesire bosh brenda maxlen
        if not line:
            continue
        out.append(list(reversed(line)))
        # tunel i gjere: vija + nje vije paralele ngjitur (per hapesire rrotullimi)
        for e in NB6:
            if abs(int(np.dot(e, d))) == 1:
                continue
            par = []
            for c in line:
                c2 = tuple(int(v) for v in np.array(c) + e)
                if s.grid[c2] >= 0:
                    par.append(c2)
            both = sorted(set(line + par), key=lambda c: -np.abs(np.array(c) - h).sum())
            if len(both) <= 2 * maxlen:
                out.append(both)
    out.sort(key=len)
    return out


def try_excavate(hole, removal_cells, refill=6):
    """Provo gërmimin me heqjen e kubave në removal_cells. Kthen True nëse u pranua."""
    C0 = s.nc
    snap = s.snapshot()
    for cell in removal_cells:
        i = s.grid[cell]
        if i < 0:
            continue
        ap = articulation(s.pos, s.grid, s.n)
        if ap[i] or not park(i, hole):
            s.restore(snap)
            return False
    if not fill_hole(hole):
        s.restore(snap)
        return False
    for _ in range(refill + 2 * len(removal_cells)):
        if not s.fill_step(articulation(s.pos, s.grid, s.n), max_try=12):
            break
    if s.nc > C0 and s.budget() >= 0:
        return True
    s.restore(snap)
    return False


t0 = time.time()
best_f = s.fitness_of(s.nc, len(s.cmds))
rounds = 0
while time.time() - t0 < tl:
    rounds += 1
    improved = False
    holes = [tuple(int(v) for v in c) for c in s.empty_target_cells()]
    if SEED:
        rng.shuffle(holes)
    for hole in holes:
        if time.time() - t0 > tl:
            break
        if s.grid[hole] >= 0:
            continue
        # fqinjët e zënë: së pari 6 fqinjët e drejtpërdrejtë, pastaj 12 diagonalet në rrafsh
        nb1 = [tuple(int(v) for v in np.array(hole) + d) for d in NB6]
        nb2 = []
        for dx, dy, dz in itertools.product((-1, 0, 1), repeat=3):
            if abs(dx) + abs(dy) + abs(dz) == 2:
                nb2.append((hole[0] + dx, hole[1] + dy, hole[2] + dz))
        nb1 = [c for c in nb1 if s.grid[c] >= 0]
        nb2 = [c for c in nb2 if s.grid[c] >= 0]
        options = [[c] for c in nb1] + [[c] for c in nb2] + [list(pr) for pr in itertools.combinations(nb1, 2)]
        if DEEP:
            # rrezja 2 (vetëm qelizat e zëna), çifte të përziera dhe treshe të fqinjëve të drejtpërdrejtë
            nb3 = []
            for dx, dy, dz in itertools.product((-2, -1, 0, 1, 2), repeat=3):
                if max(abs(dx), abs(dy), abs(dz)) == 2:
                    c = (hole[0] + dx, hole[1] + dy, hole[2] + dz)
                    if s.grid[c] >= 0:
                        nb3.append(c)
            options += [[a, b] for a in nb1 for b in nb2]
            options += [list(tr) for tr in itertools.combinations(nb1, 3)]
            options += [[c] for c in nb3]
            options += [list(pr) for pr in itertools.combinations(nb2, 2)]
        if DEEPER:
            options += [[a] + list(pr) for a in nb1 for pr in itertools.combinations(nb2, 2)]
            options += [list(pr) + [b] for pr in itertools.combinations(nb1, 2) for b in nb2]
        if TUNNEL:
            options = tunnels(hole) + options
        if SEED:
            first = options[:len(nb1)]
            rest = options[len(nb1):]
            rng.shuffle(rest)
            options = first + rest
        for opt in options:
            if try_excavate(hole, opt):
                f = s.fitness_of(s.nc, len(s.cmds))
                print(f'  {time.time()-t0:.0f}s: xhepi {hole} u mbush (hoqa {len(opt)}) -> C={s.nc}/{s.n} f={f:.5f}', flush=True)
                improved = True
                break
    if not improved:
        break

f = s.fitness_of(s.nc, len(s.cmds))
if OUT:
    _o = []
    for _i, _c in s.cmds:
        _o += [_i, _c]
    _o.append(-1)
    np.save(OUT, np.array(_o, dtype=np.int64))
sf = f'{p}_x.npy.score'
if f < float(open(sf).read()):
    out = []
    for i, c in s.cmds:
        out += [i, c]
    out.append(-1)
    np.save(f'{p}_x.npy', np.array(out, dtype=np.int64)); open(sf, 'w').write(str(f))
    print(f'NEW BEST {p}: C={s.nc}/{s.n} L={len(s.cmds)} f={f:.5f}')
else:
    print(f'pa permiresim ({f:.5f})')
