"""Multi-start: ekzekuton solver-in me seed/parametra te ndryshem dhe ruan me te mirin ne <P>_x.npy."""
import sys, os, time, numpy as np
from solver import Solver
R = os.environ.get("SPOC3_DIR", "SpOC3/Challenge 3 Programmable Cubes")
p, runs, tl, start = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
gc = len(sys.argv) > 5 and sys.argv[5] == 'global'
best_file = f'{p}_x.npy'
def cur_best():
    if not os.path.exists(best_file + '.score'): return 0.0
    return float(open(best_file + '.score').read())
for k in range(start, start + runs):
    rng = np.random.default_rng(1000 + k)
    pw = float(rng.choice([1.5, 2.0, 2.5, 3.0])); slack = int(rng.choice([1, 2, 3])); noise = float(rng.choice([0.5, 1.0, 2.0])); window = int(rng.choice([10, 20, 40, 60])) if os.environ.get('RANK') else -1
    t = time.time()
    s = Solver(p, R, slack=slack, pocket_w=pw, inside_pen=0, seed=k, noise=noise, global_check=gc, window=window, entry_check=bool(os.environ.get('ENTRY')))
    x = s.solve(verbose=False, time_limit=tl)
    f = s.fitness_of(s.nc, len(s.cmds))
    msg = f'run {k} pw={pw} slack={slack} noise={noise} gc={gc} w={window}: C={s.nc}/{s.n} L={len(s.cmds)} f={f:.5f} ({time.time()-t:.0f}s)'
    if f < cur_best():
        np.save(best_file, x); open(best_file + '.score', 'w').write(str(f)); msg += '  <-- NEW BEST'
    print(msg, flush=True)
