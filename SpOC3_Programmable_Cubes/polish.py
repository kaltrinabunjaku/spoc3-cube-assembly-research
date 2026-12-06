"""
Polish: niset nga zgjidhja me e mire e ruajtur (<P>_x.npy), e riprodhon, dhe pastaj vazhdon vetem me
fazen e riparimit me kerkim me te gjere (me shume kuba, rruge me te gjata, shikim me larg perpara).
Ruan rezultatin vetem nese fitness-i permiresohet.

Perdorimi: python3 polish.py ISS|JWST|Enterprise koha_s [seed] [global]
Rruga e dosjes se ESA-s merret nga variabla SPOC3_DIR.
"""
import os, sys, time
import numpy as np
from solver import Solver, articulation

R = os.environ.get("SPOC3_DIR", "SpOC3/Challenge 3 Programmable Cubes")
p, tl = sys.argv[1], float(sys.argv[2])
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
gc = len(sys.argv) > 4 and sys.argv[4] == 'global'

s = Solver(p, R, slack=2, pocket_w=2.0, inside_pen=0, seed=seed, noise=1.0, global_check=gc, entry_check=True)
x = np.load(f'{p}_x.npy')
for k in range(len(x) // 2):
    s.move_cube(int(x[2 * k]), int(x[2 * k + 1]))
best_f = s.fitness_of(s.nc, len(s.cmds))
best_cmds = list(s.cmds)
print(f'start: C={s.nc}/{s.n} L={len(s.cmds)} f={best_f:.5f}', flush=True)

t0 = time.time()
stall = 0
while time.time() - t0 < tl and s.budget() > 0 and stall < 3:
    ap = articulation(s.pos, s.grid, s.n)
    moved = (s.fill_step(ap) or s.evict_step(ap)
             or s.relay_step(ap, lookahead=8, max_opts=120)
             or s.perturb_step(ap, maxd=20, max_dest=25, max_movers=120, lookahead=10))
    if not moved:
        stall += 1          # me rastesi te re (seed ndryshon zgjedhjet e kandidateve) provo perseri
        s.rng = np.random.default_rng(seed * 1000 + stall)
        continue
    f = s.fitness_of(s.nc, len(s.cmds))
    if f < best_f:
        best_f, best_cmds = f, list(s.cmds)
        stall = 0
        print(f'  {time.time()-t0:.0f}s: C={s.nc}/{s.n} L={len(s.cmds)} f={f:.5f}', flush=True)

score_file = f'{p}_x.npy.score'
old = float(open(score_file).read()) if os.path.exists(score_file) else 0.0
if best_f < old:
    out = []
    for i, c in best_cmds:
        out += [i, c]
    out.append(-1)
    np.save(f'{p}_x.npy', np.array(out, dtype=np.int64))
    open(score_file, 'w').write(str(best_f))
    print(f'NEW BEST {p}: f={best_f:.5f}')
else:
    print(f'pa permiresim ({best_f:.5f} vs {old:.5f})')
