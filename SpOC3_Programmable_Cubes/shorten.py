"""
Shkurtimi i rrugëve: çdo bllok lëvizjesh të njëpasnjëshme të të njëjtit kub zëvendësohet me rrugën
më të shkurtër (BFS) midis pozicionit të nisjes dhe atij të mbërritjes, në gjendjen e asaj kohe.
Meqë asnjë kub tjetër nuk lëviz brenda bllokut, rruga e re është e ligjshme dhe gjendja përfundimtare
mbetet identike - vetëm me më pak komanda.

Përdorimi: python3 shorten.py ISS|JWST|Enterprise [skedari_hyrës.npy]
"""
import os, sys
import numpy as np
from solver import Solver

R = os.environ.get("SPOC3_DIR", "SpOC3/Challenge 3 Programmable Cubes")
p = sys.argv[1]
IN = sys.argv[2] if len(sys.argv) > 2 else f'{p}_x.npy'
s = Solver(p, R)
x = np.load(IN)
cmds = [(int(x[2 * k]), int(x[2 * k + 1])) for k in range(len(x) // 2)]

new = []
k = 0
saved = 0
while k < len(cmds):
    i = cmds[k][0]
    j = k
    while j < len(cmds) and cmds[j][0] == i:
        j += 1
    block = cmds[k:j]
    start = tuple(s.pos[i])
    # simulo bllokun në një kopje për të gjetur pozicionin e mbërritjes
    snap = s.snapshot()
    for _, c in block:
        s.move_cube(i, c)
    end = tuple(s.pos[i])
    s.restore(snap)
    best = [c for _, c in block]
    if end == start:
        best = []                               # bllok që kthehet në vend
    elif len(block) > 1:
        qt = s.bfs_from(i, len(block) - 1)
        if s.seen[end] == s.stamp:
            q = s.queue4[:qt, :3]
            kk = int(np.where((q[:, 0] == end[0]) & (q[:, 1] == end[1]) & (q[:, 2] == end[2]))[0][0])
            best = s.path_to(kk)
    saved += len(block) - len(best)
    for c in best:
        s.move_cube(i, c)
        new.append((i, c))
    k = j

# kontroll: riprodhim i plotë dhe krahasim
C = s.nc
f = s.fitness_of(C, len(new))
print(f'{p}: L {len(cmds)} -> {len(new)} (u kursyen {saved}), C={C}, f={f:.5f}')
out = []
for i, c in new:
    out += [i, c]
out.append(-1)
np.save(f'short_{os.path.basename(IN)}', np.array(out, dtype=np.int64))
sf = f'{p}_x.npy.score'
if f < float(open(sf).read()):
    np.save(f'{p}_x.npy', np.array(out, dtype=np.int64)); open(sf, 'w').write(str(f))
    print(f'NEW BEST {p}: f={f:.5f}')
else:
    print('pa permiresim')
