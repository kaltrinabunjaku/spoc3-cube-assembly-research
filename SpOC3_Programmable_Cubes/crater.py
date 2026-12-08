"""
Krater: gërmim i drejtuar drejt një xhepi të thellë ose drejt një kubi të ngulur me tip të gabuar.

Për një objektiv O (qelizë bosh e synuar, ose qelizë e zënë nga kub i tipit të gabuar):
  1. hiq kubat më afër O të parët (ata që s'e ndajnë grupin dhe mund të dalin në parkim larg O),
     duke kontrolluar pas çdo heqjeje:
       - nëse O është kub i gabuar: a mund të nxirret tani? Po -> nxirre në parkim, O bëhet xhep.
       - nëse O është xhep: a ka tani rrugë për një kub të tipit të duhur deri te O? Po -> fute.
  2. rimbush kraterin me mbushje greedy (me kontrollin e hyrjes).
  3. prano vetëm nëse fitness-i përmirësohet; përndryshe rikthe gjendjen.

Përdorimi: python3 crater.py ISS|JWST|Enterprise koha_s [seed] [max_heqje]
"""
import os, sys, time
import numpy as np
from solver import Solver, articulation, enterable, surr, occ_arr, emp_arr, MAPPING, disp, PAT_DIR

R = os.environ.get("SPOC3_DIR", "SpOC3/Challenge 3 Programmable Cubes")
p, tl = sys.argv[1], float(sys.argv[2])
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
MAXREM = int(sys.argv[4]) if len(sys.argv) > 4 else 40
SHIFT = os.environ.get('SHIFT') == '1'
CLUSTER = os.environ.get('CLUSTER') == '1'
rng = np.random.default_rng(SEED)
NCMODE = os.environ.get('NCMODE') == '1'
IN = os.environ.get('IN', f'{p}_x.npy')
OUT = os.environ.get('OUT')

s = Solver(p, R, slack=2, pocket_w=2.0, inside_pen=0, seed=SEED, entry_check=False)
x = np.load(IN)
for k in range(len(x) // 2):
    s.move_cube(int(x[2 * k]), int(x[2 * k + 1]))
print(f'start: C={s.nc}/{s.n} L={len(s.cmds)} f={s.fitness_of(s.nc, len(s.cmds)):.5f}', flush=True)


def dead_holes():
    """Numri i qelizave bosh te synuara ku asnje kub s'mund te hyje me rrotullim."""
    return sum(not enterable(s.grid, int(c[0]), int(c[1]), int(c[2]), surr, occ_arr, emp_arr, MAPPING, disp, PAT_DIR)
               for c in s.empty_target_cells())


def park(i, center, mind=4, maxd=60):
    """Çoje kubin i në një qelizë jo-synim, të paktën mind larg qendrës."""
    qt = s.bfs_from(i, maxd)
    q = s.queue4[1:qt]
    if len(q) == 0:
        return False
    cells = q[:, :3]
    far = np.abs(cells - np.array(center)).max(1) >= mind
    free = s.tgrid[cells[:, 0], cells[:, 1], cells[:, 2]] < 0
    idx = np.where(far & free)[0]
    if len(idx) == 0:
        return False
    k = int(idx[0]) + 1
    for cmd in s.path_to(k):
        s.move_cube(i, cmd)
    return True


def path_to_cell(i, cell, maxd=80):
    qt = s.bfs_from(i, maxd)
    if s.seen[cell] != s.stamp:
        return None
    q = s.queue4[:qt, :3]
    k = int(np.where((q[:, 0] == cell[0]) & (q[:, 1] == cell[1]) & (q[:, 2] == cell[2]))[0][0])
    return s.path_to(k)


def try_fill(hole):
    """Fut në xhep një kub të tipit të duhur (së pari të gabuarit, pastaj të saktët nga larg)."""
    t = s.tgrid[hole]
    ap = articulation(s.pos, s.grid, s.n)
    h = np.array(hole)
    wrong = [i for i in range(s.n) if s.types[i] == t and not ap[i] and not s.correct(i)]
    wrong.sort(key=lambda i: np.abs(s.pos[i] - h).sum())
    for i in wrong[:25]:
        path = path_to_cell(i, hole)
        if path is not None:
            for cmd in path:
                s.move_cube(i, cmd)
            return True
    return False


def crater(obj):
    """Gërmo drejt objektivit obj. Kthen True nëse u pranua."""
    f0 = s.fitness_of(s.nc, len(s.cmds))
    C0, D0 = s.nc, dead_holes()
    snap = s.snapshot()
    o = np.array(obj)
    removed = 0
    done = False
    for _ in range(MAXREM + 1):
        occ = s.grid[obj]
        if occ >= 0:
            # objektivi është kub i gabuar: provo ta nxjerrësh
            ap = articulation(s.pos, s.grid, s.n)
            if not ap[occ] and park(int(occ), obj):
                removed += 1
                continue            # tani obj është xhep; vazhdo në degën tjetër
        else:
            if try_fill(obj):
                done = True
                break
        if removed >= MAXREM:
            break
        # hiq kubin e lëvizshëm më afër objektivit
        ap = articulation(s.pos, s.grid, s.n)
        d = np.sqrt(((s.pos - o) ** 2).sum(1)) + 0.01 * rng.random(s.n)
        d[ap] = 1e9
        if s.grid[obj] >= 0:
            d[s.grid[obj]] = 1e9
        order = np.argsort(d)[:10]
        ok = False
        for i in order:
            if d[i] >= 1e9:
                break
            if park(int(i), obj):
                ok = True
                break
        if not ok:
            break
        removed += 1
    if not done:
        s.restore(snap)
        return False
    # sa krateri eshte i hapur: mbush se pari xhepat e tjere perreth (me te thellet se pari)
    if CLUSTER:
        for _ in range(12):
            near = [tuple(int(v) for v in c) for c in s.empty_target_cells()
                    if np.abs(c - o).max() <= 3]
            if not near:
                break
            near.sort(key=lambda c: -sum(s.grid[c[0] + d[0], c[1] + d[1], c[2] + d[2]] >= 0
                                           for d in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1))))
            if not any(try_fill(c) for c in near):
                break
    # rimbush kraterin
    s.entry_check = True
    for _ in range(2 * removed + 15):
        if not s.fill_step(articulation(s.pos, s.grid, s.n), max_try=15):
            s.entry_check = False
            ok = s.fill_step(articulation(s.pos, s.grid, s.n), max_try=15)
            s.entry_check = True
            if not ok:
                break
    s.entry_check = False
    if s.fitness_of(s.nc, len(s.cmds)) < f0 or (NCMODE and s.nc > C0):
        return True
    # pranim i zgjeruar: njesoj kuba te sakte, por me pak xhepa te pahyrshem
    if SHIFT and s.nc == C0 and dead_holes() < D0:
        return 'shift'
    s.restore(snap)
    return False


t0 = time.time()
BEST = [s.fitness_of(s.nc, len(s.cmds)), list(s.cmds)]
while time.time() - t0 < tl:
    improved = False
    objs = [tuple(int(v) for v in c) for c in s.empty_target_cells()]
    objs += [tuple(int(v) for v in s.pos[i]) for i in range(s.n)
             if not s.correct(i) and s.tgrid[tuple(s.pos[i])] >= 0]
    rng.shuffle(objs)
    for obj in objs:
        if time.time() - t0 > tl:
            break
        r = crater(obj)
        if r:
            f = s.fitness_of(s.nc, len(s.cmds))
            tag = ' (xhepi u zhvendos)' if r == 'shift' else ''
            print(f'  {time.time()-t0:.0f}s: krater te {obj}{tag} -> C={s.nc}/{s.n} L={len(s.cmds)} f={f:.5f}', flush=True)
            improved = True
            if s.fitness_of(s.nc, len(s.cmds)) < BEST[0]:
                BEST[0] = s.fitness_of(s.nc, len(s.cmds)); BEST[1] = list(s.cmds)
    if not improved:
        break

if not NCMODE:
    s.cmds = BEST[1]
    f = BEST[0]
else:
    f = s.fitness_of(s.nc, len(s.cmds))
if OUT:
    o_ = []
    for i, c in s.cmds:
        o_ += [i, c]
    o_.append(-1)
    np.save(OUT, np.array(o_, dtype=np.int64))
sf = f'{p}_x.npy.score'
if f < float(open(sf).read()):
    out = []
    for i, c in s.cmds:
        out += [i, c]
    out.append(-1)
    np.save(f'{p}_x.npy', np.array(out, dtype=np.int64)); open(sf, 'w').write(str(f))
    print(f'NEW BEST {p}: L={len(s.cmds)} f={f:.5f}')
else:
    print(f'pa permiresim ({f:.5f})')
