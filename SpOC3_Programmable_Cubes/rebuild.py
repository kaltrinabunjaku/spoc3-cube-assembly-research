"""
Rindërtim lokal: për xhepat e thellë që gërmimi s'i hap.

Për një xhep H dhe një rreze r:
  1. çmonto bllokun rreth H: hiq një nga një kubat brenda rrezes r (më të largëtit nga H së pari,
     vetëm ata që s'e ndajnë grupin dhe mund të dalin) dhe çoji në parkim jashtë bllokut,
  2. rindërto me mbushje greedy ME kontrollin e hyrjes të ndezur, që xhepat të mbushen para fqinjëve,
  3. prano vetëm nëse numri i kubave të saktë rritet; përndryshe rikthe gjendjen.

Përdorimi: python3 rebuild.py ISS|JWST|Enterprise koha_s [seed]
"""
import os, sys, time
import numpy as np
from solver import Solver, articulation

R = os.environ.get("SPOC3_DIR", "SpOC3/Challenge 3 Programmable Cubes")
p, tl = sys.argv[1], float(sys.argv[2])
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
rng = np.random.default_rng(SEED)
NCMODE = os.environ.get('NCMODE') == '1'
BIG = [(10, 250), (12, 400)] if (len(sys.argv) > 4 and sys.argv[4] == 'big') else []

RANKW = int(os.environ.get('RANKW', '-1'))   # >=0: rindërto sipas renditjes nga zbërthimi i synimit
s = Solver(p, R, slack=2, pocket_w=2.0, inside_pen=0, seed=SEED, entry_check=False, window=RANKW)
IN = os.environ.get('IN', f'{p}_x.npy')
OUT = os.environ.get('OUT')
x = np.load(IN)
for k in range(len(x) // 2):
    s.move_cube(int(x[2 * k]), int(x[2 * k + 1]))
print(f'start: C={s.nc}/{s.n} L={len(s.cmds)} f={s.fitness_of(s.nc, len(s.cmds)):.5f}', flush=True)


def park(i, center, rad, maxd=50):
    qt = s.bfs_from(i, maxd)
    q = s.queue4[1:qt]
    if len(q) == 0:
        return False
    cells = q[:, :3]
    far = np.abs(cells - np.array(center)).max(1) >= rad + 2
    free = s.tgrid[cells[:, 0], cells[:, 1], cells[:, 2]] < 0
    idx = np.where(far & free)[0]
    if len(idx) == 0:
        return False
    k = int(idx[0]) + 1
    for cmd in s.path_to(k):
        s.move_cube(i, cmd)
    return True


def rebuild(center, rad, max_remove):
    C0 = s.nc
    snap = s.snapshot()
    c = np.array(center)
    removed = 0
    while removed < max_remove:
        ap = articulation(s.pos, s.grid, s.n)
        d = np.abs(s.pos - c).max(1)
        inside = np.where((d <= rad) & (~ap))[0]
        if len(inside) == 0:
            break
        # më të largëtit së pari (çmontim nga jashtë drejt brenda)
        order = inside[np.argsort(-(np.abs(s.pos[inside] - c).sum(1) + 0.1 * rng.random(len(inside))))]
        ok = False
        for i in order[:12]:
            if park(int(i), center, rad):
                ok = True
                break
        if not ok:
            break
        removed += 1
    if removed == 0:
        s.restore(snap)
        return False
    # rindërtim me kontrollin e hyrjes
    s.entry_check = True
    for _ in range(3 * removed + 15):
        if not s.fill_step(articulation(s.pos, s.grid, s.n), max_try=15):
            # kontrolli i hyrjes mund të bllokojë gjithçka: provo një hap pa të
            s.entry_check = False
            ok = s.fill_step(articulation(s.pos, s.grid, s.n), max_try=15)
            s.entry_check = True
            if not ok:
                break
    s.entry_check = False
    if s.fitness_of(s.nc, len(s.cmds)) < s.fitness_of(C0, snap[2]) or (NCMODE and s.nc > C0):
        return True
    s.restore(snap)
    return False


t0 = time.time()
while time.time() - t0 < tl:
    improved = False
    holes = [tuple(int(v) for v in c) for c in s.empty_target_cells()]
    rng.shuffle(holes)
    if BIG and holes:
        H = np.array(holes)
        cen = tuple(int(v) for v in np.round(H.mean(0)))
        holes = [cen] + holes
    for hole in holes:
        if time.time() - t0 > tl:
            break
        if s.grid[hole] >= 0 and not BIG:
            continue
        for rad, mr in [(2, 8), (2, 15), (3, 15), (3, 25), (4, 30), (5, 45), (5, 70), (6, 90), (7, 120), (8, 160)] + BIG:
            if rebuild(hole, rad, mr):
                f = s.fitness_of(s.nc, len(s.cmds))
                print(f'  {time.time()-t0:.0f}s: rindërtim rreth {hole} (r={rad}, max {mr}) -> C={s.nc}/{s.n} f={f:.5f}', flush=True)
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
    for i, cmd in s.cmds:
        out += [i, cmd]
    out.append(-1)
    np.save(f'{p}_x.npy', np.array(out, dtype=np.int64)); open(sf, 'w').write(str(f))
    print(f'NEW BEST {p}: C={s.nc}/{s.n} L={len(s.cmds)} f={f:.5f}')
else:
    print(f'pa permiresim ({f:.5f})')
