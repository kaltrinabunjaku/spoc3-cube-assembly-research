"""Llogarit fitness-in ZYRTAR me kodin e ESA-s. Perdorimi: python3 verify.py ISS [rruga_e_dosjes_se_sfides]"""
import sys, os, numpy as np
p = sys.argv[1]
root = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else "SpOC3/Challenge 3 Programmable Cubes")
x = np.load(f'{p}_x.npy')
os.chdir(root); sys.path.insert(0, root)
from programmable_cubes_UDP import programmable_cubes_UDP
udp = programmable_cubes_UDP(p)
full = np.full(2 * udp.setup['max_cmds'] + 1, -1); full[:len(x)] = x
print(p, 'fitness zyrtar:', udp.fitness(full))
