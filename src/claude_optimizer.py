import sys
import time
import random
from collections import deque

import numpy as np
import networkx as nx

import os, sys
REF = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "esa_reference"))
sys.path.insert(0, REF)   # që të gjenden programmable_cubes_UDP dhe CubeMoveset
os.chdir(REF)             # që "problems/ISS.json" dhe data/ të gjenden

from programmable_cubes_UDP import programmable_cubes_UDP, ProgrammableCubes, check_if_move_is_valid

DIRS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
ALPHA = 0.1


class Solver:
    def __init__(self, problem, seed=0):
        random.seed(seed)
        self.udp = programmable_cubes_UDP(problem)
        setup = self.udp.setup
        self.max_cmds = setup['max_cmds']
        self.num_types = setup['num_cube_types']
        self.init_pos = np.load('{}/Initial_Config.npy'.format(setup['path']))
        self.types = np.asarray(self.udp.initial_cube_types)
        self.n = len(self.init_pos)

        # simulatori zyrtar (e perdorim per ekzekutim real)
        self.cubes = ProgrammableCubes(self.init_pos)
        self.ms = self.cubes.moveset

        # offsets e 5x5 grid-it per cdo aks, si tuple
        self.diffs = [[tuple(int(v) for v in row) for row in self.ms.diffs_to_surrounding[a]]
                      for a in range(3)]

        tp = self.udp.target_cube_positions
        tt = self.udp.target_cube_types
        self.target_slots = {t: set(map(tuple, tp[tt == t].tolist())) for t in range(self.num_types)}

        # pozita -> id e kubit
        self.pos2id = {tuple(int(v) for v in p): i for i, p in enumerate(self.cubes.cube_position)}
        self.chrom = []  # lista (cube, cmd)

    # ------------------------------------------------------------------ helpers
    def pos(self, c):
        return tuple(int(v) for v in self.cubes.cube_position[c])

    def moves_from(self, p):
        """Levizjet e lejuara per nje kub ne pozicionin p (pos2id nuk duhet te permbaje kubin vete)."""
        px, py, pz = p
        out = []
        occ = self.pos2id
        for cmd in range(6):
            axis, d = cmd // 2, cmd % 2
            occupance = np.array([(px + dx, py + dy, pz + dz) in occ for dx, dy, dz in self.diffs[axis]])
            ok, which = check_if_move_is_valid(d, occupance, self.ms.move_pattern_mapping,
                                               self.ms.move_patterns_occupied, self.ms.move_patterns_empty)
            if ok:
                disp = self.ms.displacements[axis * self.ms.number_moves + which]
                out.append((cmd, (px + int(disp[0]), py + int(disp[1]), pz + int(disp[2]))))
        return out

    def articulation_ids(self):
        G = nx.Graph()
        G.add_nodes_from(range(self.n))
        for p, i in self.pos2id.items():
            for dx, dy, dz in DIRS[::2]:  # vetem +x,+y,+z qe mos ti dyfishojme
                j = self.pos2id.get((p[0] + dx, p[1] + dy, p[2] + dz))
                if j is not None:
                    G.add_edge(i, j)
        return set(nx.articulation_points(G))

    def bfs(self, c, goals, max_nodes):
        """BFS per kubin c drejt cilitdo goal. Kthen listen e komandave ose None."""
        start = self.pos(c)
        self.pos2id.pop(start)
        prev = {start: None}
        dq = deque([start])
        found = None
        try:
            while dq and len(prev) < max_nodes:
                p = dq.popleft()
                if p in goals:
                    found = p
                    break
                for cmd, q in self.moves_from(p):
                    if q not in prev and q not in self.pos2id:
                        prev[q] = (p, cmd)
                        dq.append(q)
        finally:
            self.pos2id[start] = c
        if found is None:
            return None
        cmds = []
        p = found
        while prev[p] is not None:
            p, cmd = prev[p][0], prev[p][1]
            cmds.append(cmd)
            # p tani eshte paraardhesi; vazhdojme
        cmds.reverse()
        return cmds

    def execute(self, c, cmds):
        for cmd in cmds:
            old = self.pos(c)
            ok = self.cubes.apply_single_update_step(c, cmd)
            if not ok:
                return False  # simulatori nuk pajtohet me planin tone
            new = self.pos(c)
            del self.pos2id[old]
            self.pos2id[new] = c
            self.chrom.append((c, cmd))
        return True

    def random_moves(self, c, k=3):
        start = self.pos(c)
        for _ in range(k):
            p = self.pos(c)
            self.pos2id.pop(p)
            opts = [(cmd, q) for cmd, q in self.moves_from(p) if q not in self.pos2id]
            self.pos2id[p] = c
            if not opts:
                return
            cmd, _q = random.choice(opts)
            if not self.execute(c, [cmd]):
                return

    def count_correct(self):
        by_type = {t: set() for t in range(self.num_types)}
        for c in range(self.n):
            by_type[int(self.types[c])].add(self.pos(c))
        return sum(len(self.target_slots[t] & by_type[t]) for t in range(self.num_types))

    def score(self, C, L):
        return (1 - ALPHA) * C / self.n + ALPHA * (1 - L / self.max_cmds)

    # ------------------------------------------------------------------ main loop
    def run(self, time_limit=600, sample=25, max_nodes=3000, patience=400):
        t0 = time.time()
        history = [(0, self.count_correct())]  # (L, C)
        stagnation = 0
        best_C = history[0][1]

        while len(self.chrom) < self.max_cmds - 60 and time.time() - t0 < time_limit:
            by_type = {t: set() for t in range(self.num_types)}
            for c in range(self.n):
                by_type[int(self.types[c])].add(self.pos(c))
            wrong = [c for c in range(self.n) if self.pos(c) not in self.target_slots[int(self.types[c])]]
            if not wrong:
                break
            free = {t: self.target_slots[t] - by_type[t] for t in range(self.num_types)}
            art = self.articulation_ids()
            movable = [c for c in wrong if c not in art]
            random.shuffle(movable)

            best = None
            for c in movable[:sample]:
                path = self.bfs(c, free[int(self.types[c])], max_nodes)
                if path and (best is None or len(path) < len(best[1])):
                    best = (c, path)

            if best is not None:
                c, path = best
                self.execute(c, path)
            else:
                # shake: levize rastesisht disa kuba te lire
                pool = movable if movable else [c for c in range(self.n) if c not in art]
                if not pool:
                    break
                for c in random.sample(pool, min(5, len(pool))):
                    self.random_moves(c, 3)

            C = self.count_correct()
            history.append((len(self.chrom), C))
            if C > best_C:
                best_C, stagnation = C, 0
            else:
                stagnation += 1
            if len(history) % 20 == 0:
                print("hapa={:6d}  korrekte={}/{}  koha={:.0f}s".format(len(self.chrom), C, self.n, time.time() - t0))
            if stagnation > patience:
                print("Stagnim - ndalem.")
                break

        # prefiksi me score me te mire
        bestL = max(history, key=lambda h: self.score(h[1], h[0]))[0]
        return self.build_chromosome(bestL)

    def build_chromosome(self, L):
        x = []
        for c, cmd in self.chrom[:L]:
            x += [c, cmd]
        pad = self.max_cmds - L
        x += [-1, 0] * pad  # bosh; -1 i pare e ndalon vleresimin
        x += [-1]
        return np.array(x, dtype=int)


if __name__ == "__main__":
    problem = sys.argv[1] if len(sys.argv) > 1 else "ISS"
    s = Solver(problem)
    x = s.run(time_limit=600)
    fit = s.udp.fitness(x)
    print("FITNESS (me e vogel = me mire, min -1):", fit)
    np.save("best_{}.npy".format(problem), x)

    # per submit:
    # from submission_helper import create_submission
    # create_submission("spoc-3-programmable-cubes", problem.lower(), x.tolist(),
    #                   "submission_file.json", "emri", "pershkrimi")