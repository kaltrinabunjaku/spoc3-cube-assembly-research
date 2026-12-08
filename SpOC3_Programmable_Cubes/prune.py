"""
Heqja e lëvizjeve të tepërta (pruning).

Një kub që niset nga pozicioni P dhe pas disa lëvizjesh kthehet përsëri në P ka bërë një "sythe".
Ato lëvizje mund të hiqen, nëse pa to të gjitha lëvizjet e tjera mbeten të ligjshme dhe numri
i kubave të saktë në fund nuk bie. Kontrollohet me riprodhim të plotë të sekuencës.

Përdorimi: python3 prune.py ISS|JWST|Enterprise koha_s [skedari_hyrës.npy]
Ruan te <P>_x.npy vetëm nëse fitness-i del më i mirë se më i miri i ruajtur.
"""
import os, sys, time
import numpy as np
from solver import Solver, try_move, articulation, NB6, surr, occ_arr, emp_arr, MAPPING, disp

R = os.environ.get("SPOC3_DIR", "SpOC3/Challenge 3 Programmable Cubes")
p, tl = sys.argv[1], float(sys.argv[2])
IN = sys.argv[3] if len(sys.argv) > 3 else f'{p}_x.npy'
s = Solver(p, R)
x = np.load(IN)
cmds = [(k, int(x[2 * k]), int(x[2 * k + 1])) for k in range(len(x) // 2)]


def replay(cmds):
    """Kthen (C, True) nëse të gjitha lëvizjet janë të ligjshme, përndryshe (None, False)."""
    s.reset_state()
    for _, i, c in cmds:
        a, b, cc = s.pos[i]
        if try_move(s.grid, a, b, cc, c, surr, occ_arr, emp_arr, MAPPING) < 0:
            return None, False
        # rregulli i dyte i ESA-s: heqja e kubit nuk duhet ta ndaje grupin
        nn = sum(s.grid[a + d[0], b + d[1], cc + d[2]] >= 0 for d in NB6)
        if nn > 1 and articulation(s.pos, s.grid, s.n)[i]:
            return None, False
        s.move_cube(i, c)
    return s.nc, True


def loops(cmds):
    """Sythet si bashkësi id-sh lëvizjesh: (gjatësia, kubi, [id]), më të gjatat së pari."""
    s.reset_state()
    hist = {}
    for (uid, i, c) in cmds:
        hist.setdefault(i, []).append((uid, tuple(s.pos[i])))
        s.move_cube(i, c)
    final = {i: tuple(s.pos[i]) for i in hist}
    out = []
    for i, h in hist.items():
        posl = [q for _, q in h] + [final[i]]
        first = {}
        for j, q in enumerate(posl):
            if q in first:
                a = first[q]
                out.append((j - a, i, [h[t][0] for t in range(a, j)]))
                first[q] = j          # sythe të njëpasnjëshme, jo të mbivendosura
            else:
                first[q] = j
    out.sort(key=lambda t: -t[0])
    return out


C0, ok = replay(cmds)
assert ok
f0 = s.fitness_of(C0, len(cmds))
print(f'start: C={C0} L={len(cmds)} f={f0:.5f}', flush=True)
t0 = time.time()
changed = True
while changed and time.time() - t0 < tl:
    changed = False
    removed = set()
    for ln, i, ids in loops(cmds):
        if time.time() - t0 > tl:
            break
        if removed & set(ids):
            continue
        drop = set(ids)
        new = [cmd for cmd in cmds if cmd[0] not in drop]
        C, ok = replay(new)
        if ok and C >= C0:
            cmds, C0 = new, C
            removed |= drop
            changed = True
    print(f'  {time.time()-t0:.0f}s: pas kalimit C={C0} L={len(cmds)} f={s.fitness_of(C0, len(cmds)):.5f}', flush=True)

f = s.fitness_of(C0, len(cmds))
out = []
for _, i, c in cmds:
    out += [i, c]
out.append(-1)
np.save(f'pruned_{os.path.basename(IN)}', np.array(out, dtype=np.int64))
sf = f'{p}_x.npy.score'
if f < float(open(sf).read()):
    np.save(f'{p}_x.npy', np.array(out, dtype=np.int64)); open(sf, 'w').write(str(f))
    print(f'NEW BEST {p}: C={C0} L={len(cmds)} f={f:.5f}')
else:
    print(f'pa permiresim ({f:.5f})')
