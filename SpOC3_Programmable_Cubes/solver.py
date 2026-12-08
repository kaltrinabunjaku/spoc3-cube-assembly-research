"""
SpOC-3 Programmable Cubes (GECCO 2024, ESA ACT) - zgjidhje greedy me BFS.

ALGORITMI
---------
Gjendja: pozicionet e N kubave ne nje grid 3D. Qellimi: cdo qelize e synuar te kete kub te llojit te duhur,
me sa me pak komanda.

Ne cdo iteracion:
  0. Llogarit "articulation points" (Tarjan). Keta kuba NUK mund te levizin (grupi do te ndahej).
  1. MBUSHJE (fill): per cdo lloj t, BFS e kundert multi-source nga qelizat e lira te synuara te llojit t
     -> per cdo kub kandidat kosto e perafert = 1 + dist[pas levizjes se pare].
     Per kandidatet me te mire: BFS i sakte perpara (qeliza e kubit e liruar), zgjidh synimin me
     piket me te mira (rruge e shkurter + preferim per "xhepa" me shume fqinje te zene).
     Kontroll anti-mbyllje: refuzo nese kjo mbushje krijon nje zgaver te mbyllur qe permban qeliza bosh te synuara.
  2. DEBIM (evict): nje kub i llojit te gabuar qe zen nje qelize te synuar del ne nje qelize jo-synim.
  3. STAFETE (relay): nje kub i sakte kalon ne nje synim tjeter te lire te te njejtit lloj
     - pranohet vetem nese me shikim perpara (disa mbushje greedy) rritet numri i kubave te sakte.
  4. PERTURBIM: nje kub i gabuar zhvendoset ne nje qelize parkimi - po ashtu me shikim perpara.
  Ne fund kromozomi shkurtohet te prefiksi me fitness me te mire (komandat e teperta kushtojne).

Rregullat e levizjes jane identike me CubeMoveset.py / programmable_cubes_UDP.py te ESA
(verifikuar: fitness i brendshem == fitness zyrtar).

Perdorimi:  python3 solver.py ISS|JWST|Enterprise <dosja "Challenge 3 Programmable Cubes"> [time_limit_s]
"""
import json, sys, time
import numpy as np
from numba import njit

# ------------------------------------------------------------------ moveset (identik me ESA)
OCC = [[7,8],[6,11],[15,16],[12,17],[6,7],[11,15],[16,17],[8,12],
       [16],[7],[11],[12],[12],[11],[16],[7]]
EMP = [[12,16,17],[7,8,12],[6,7,11],[11,15,16],[11,15,16],[12,16,17],[7,8,12],[6,7,11],
       [14,15,10,11,6,7],[8,9,12,13,16,17],[12,6,7,8,1,2],[11,15,16,17,21,22],
       [11,6,7,8,2,3],[12,15,16,17,20,21],[17,18,12,13,7,8],[5,6,10,11,15,16]]
MAPPING = np.array([[0,1,2,3,8,9,10,11],[4,5,6,7,12,13,14,15]], dtype=np.int64)
DIFFS = [[1,0],[0,1],[-1,0],[0,-1],[-1,0],[0,-1],[1,0],[0,1],
         [-1,-1],[1,1],[-1,1],[1,-1],[1,1],[-1,-1],[1,-1],[-1,1]]

occ_arr = np.full((16, 2), -1, np.int64)
emp_arr = np.full((16, 6), -1, np.int64)
for _i in range(16):
    occ_arr[_i, :len(OCC[_i])] = OCC[_i]
    emp_arr[_i, :len(EMP[_i])] = EMP[_i]

disp = np.zeros((3, 16, 3), np.int64)
for _i, (_j, _k) in enumerate(DIFFS):
    disp[0, _i] = [_j, _k, 0]   # x-y (rreth z)  komandat 0,1
    disp[1, _i] = [0, _j, _k]   # y-z (rreth x)  komandat 2,3
    disp[2, _i] = [_j, 0, _k]   # x-z (rreth y)  komandat 4,5

surr = np.zeros((3, 24, 3), np.int64)
_c = 0
for _i in [2, 1, 0, -1, -2]:
    for _j in [-2, -1, 0, 1, 2]:
        if _i != 0 or _j != 0:
            surr[0, _c] = [_j, _i, 0]; surr[1, _c] = [0, _j, _i]; surr[2, _c] = [_j, 0, _i]; _c += 1

# drejtimi (0=ccw, 1=cw) i cdo pattern-i
PAT_DIR = np.zeros(16, np.int64)
PAT_DIR[MAPPING[1]] = 1

NB6 = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]], np.int64)

# ------------------------------------------------------------------ kernel-at numba
@njit(cache=True)
def try_move(grid, x, y, z, cmd, surr, occ_arr, emp_arr, mapping):
    """Indeksi i pattern-it (0..15) qe aplikohet, ose -1 nese levizja eshte e paligjshme."""
    a = cmd // 2
    d = cmd % 2
    occ = np.zeros(24, np.bool_)
    for k in range(24):
        occ[k] = grid[x + surr[a, k, 0], y + surr[a, k, 1], z + surr[a, k, 2]] >= 0
    for t in range(8):
        i = mapping[d, t]
        ok = True
        for q in range(2):
            idx = occ_arr[i, q]
            if idx >= 0 and not occ[idx]:
                ok = False
        if not ok:
            continue
        for q in range(6):
            idx = emp_arr[i, q]
            if idx >= 0 and occ[idx]:
                ok = False
                break
        if ok:
            return i
    return -1


@njit(cache=True)
def articulation(pos, grid, n):
    """Tarjan iterativ -> bool[n]: True nese heqja e kubit e ndan grupin."""
    disc = np.full(n, -1, np.int64)
    low = np.zeros(n, np.int64)
    parent = np.full(n, -1, np.int64)
    ap = np.zeros(n, np.bool_)
    it = np.zeros(n, np.int64)
    stack = np.zeros(n, np.int64)
    nb6 = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])
    timer = 0
    for root in range(n):
        if disc[root] >= 0:
            continue
        sp = 0
        stack[sp] = root; sp += 1
        disc[root] = timer; low[root] = timer; timer += 1
        children = 0
        while sp > 0:
            u = stack[sp - 1]
            if it[u] < 6:
                k = it[u]; it[u] += 1
                v = grid[pos[u, 0] + nb6[k, 0], pos[u, 1] + nb6[k, 1], pos[u, 2] + nb6[k, 2]]
                if v < 0:
                    continue
                if disc[v] < 0:
                    parent[v] = u
                    disc[v] = timer; low[v] = timer; timer += 1
                    stack[sp] = v; sp += 1
                    if u == root:
                        children += 1
                elif v != parent[u]:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                sp -= 1
                p = parent[u]
                if p >= 0:
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if p != root and low[u] >= disc[p]:
                        ap[p] = True
        if children > 1:
            ap[root] = True
    return ap


@njit(cache=True)
def reverse_bfs(grid, tcells, dist, queue, lo, surr, occ_arr, emp_arr, mapping, disp, pat_dir):
    """BFS e kundert multi-source nga qelizat tcells (te lira).
    dist[cell] = levizjet minimale te nje kubi 'fantazme' nga cell deri te nje prej tyre."""
    dist[:] = -1
    X, Y, Z = grid.shape
    qh = 0; qt = 0
    for k in range(tcells.shape[0]):
        x = tcells[k, 0]; y = tcells[k, 1]; z = tcells[k, 2]
        dist[x, y, z] = 0
        queue[qt, 0] = x; queue[qt, 1] = y; queue[qt, 2] = z; qt += 1
    while qh < qt:
        fx = queue[qh, 0]; fy = queue[qh, 1]; fz = queue[qh, 2]; qh += 1
        dcur = dist[fx, fy, fz]
        for a in range(3):
            for i in range(16):
                ex = fx - disp[a, i, 0]; ey = fy - disp[a, i, 1]; ez = fz - disp[a, i, 2]
                if ex < lo or ey < lo or ez < lo or ex >= X - lo or ey >= Y - lo or ez >= Z - lo:
                    continue
                if grid[ex, ey, ez] >= 0 or dist[ex, ey, ez] >= 0:
                    continue
                j = try_move(grid, ex, ey, ez, 2 * a + pat_dir[i], surr, occ_arr, emp_arr, mapping)
                if j >= 0 and disp[a, j, 0] == disp[a, i, 0] and disp[a, j, 1] == disp[a, i, 1] and disp[a, j, 2] == disp[a, i, 2]:
                    dist[ex, ey, ez] = dcur + 1
                    queue[qt, 0] = ex; queue[qt, 1] = ey; queue[qt, 2] = ez; qt += 1
    return qt


@njit(cache=True)
def forward_bfs(grid, sx, sy, sz, par, pcmd, seen, stamp, queue, lo, maxd,
                surr, occ_arr, emp_arr, mapping, disp):
    """BFS perpara per nje kub (qeliza e tij duhet te jete e liruar ne grid). seen perdor 'stamp'.
    Kthen numrin e qelizave te vizituara (queue[:qt] me x,y,z,dist)."""
    X, Y, Z = grid.shape
    queue[0, 0] = sx; queue[0, 1] = sy; queue[0, 2] = sz; queue[0, 3] = 0
    qh = 0; qt = 1
    seen[sx, sy, sz] = stamp
    par[0] = -1
    while qh < qt:
        x = queue[qh, 0]; y = queue[qh, 1]; z = queue[qh, 2]; dd = queue[qh, 3]
        if dd < maxd:
            for cmd in range(6):
                j = try_move(grid, x, y, z, cmd, surr, occ_arr, emp_arr, mapping)
                if j < 0:
                    continue
                a = cmd // 2
                nx = x + disp[a, j, 0]; ny = y + disp[a, j, 1]; nz = z + disp[a, j, 2]
                if nx < lo or ny < lo or nz < lo or nx >= X - lo or ny >= Y - lo or nz >= Z - lo:
                    continue
                if seen[nx, ny, nz] == stamp:
                    continue
                seen[nx, ny, nz] = stamp
                queue[qt, 0] = nx; queue[qt, 1] = ny; queue[qt, 2] = nz; queue[qt, 3] = dd + 1
                par[qt] = qh; pcmd[qt] = cmd
                qt += 1
        qh += 1
    return qt


@njit(cache=True)
def best_target_in_bfs(grid, tgrid, ttype, queue, qt, slack, pocket_w):
    """Nga rezultati i BFS: zgjidh qelizen e synuar te llojit ttype me piket me te mira
    (distanca - pocket_w * fqinje te zene), duke pare deri ne distancen_min + slack."""
    nb6 = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])
    best = -1; bests = 1e18; dmin = -1
    for k in range(1, qt):
        x = queue[k, 0]; y = queue[k, 1]; z = queue[k, 2]; d = queue[k, 3]
        if dmin >= 0 and d > dmin + slack:
            break
        if tgrid[x, y, z] != ttype:
            continue
        if dmin < 0:
            dmin = d
        nocc = 0
        for q in range(6):
            if grid[x + nb6[q, 0], y + nb6[q, 1], z + nb6[q, 2]] >= 0:
                nocc += 1
        sc = d - pocket_w * nocc
        if sc < bests:
            bests = sc; best = k
    return best


@njit(cache=True)
def count_reachable(grid, sx, sy, sz, cells, par, pcmd, seen, stamp, queue, lo,
                    surr, occ_arr, emp_arr, mapping, disp):
    """Sa nga 'cells' (qeliza bosh te synuara) arrihen nga nje fantazme qe niset ne (sx,sy,sz)."""
    forward_bfs(grid, sx, sy, sz, par, pcmd, seen, stamp, queue, lo, 1 << 30,
                surr, occ_arr, emp_arr, mapping, disp)
    c = 0
    for k in range(cells.shape[0]):
        if seen[cells[k, 0], cells[k, 1], cells[k, 2]] == stamp:
            c += 1
    return c


@njit(cache=True)
def creates_cavity(grid, tgrid, cx, cy, cz, seen, stamp, queue, limit):
    """Pasi qeliza (cx,cy,cz) u mbush: per cdo fqinj bosh, flood-fill i hapesires bosh (6-fqinjesi).
    Nese komponenti mbaron para 'limit' qelizash (zgavra e mbyllur) dhe permban synim bosh -> True."""
    nb6 = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])
    X, Y, Z = grid.shape
    for s0 in range(6):
        sx = cx + nb6[s0, 0]; sy = cy + nb6[s0, 1]; sz = cz + nb6[s0, 2]
        if grid[sx, sy, sz] >= 0 or seen[sx, sy, sz] == stamp:
            continue
        qh = 0; qt = 1
        queue[0, 0] = sx; queue[0, 1] = sy; queue[0, 2] = sz
        seen[sx, sy, sz] = stamp
        has_target = False
        escaped = False
        while qh < qt:
            x = queue[qh, 0]; y = queue[qh, 1]; z = queue[qh, 2]; qh += 1
            if tgrid[x, y, z] >= 0:
                has_target = True
            for k in range(6):
                nx = x + nb6[k, 0]; ny = y + nb6[k, 1]; nz = z + nb6[k, 2]
                if nx <= 0 or ny <= 0 or nz <= 0 or nx >= X - 1 or ny >= Y - 1 or nz >= Z - 1:
                    escaped = True
                    break
                if grid[nx, ny, nz] >= 0 or seen[nx, ny, nz] == stamp:
                    continue
                seen[nx, ny, nz] = stamp
                queue[qt, 0] = nx; queue[qt, 1] = ny; queue[qt, 2] = nz; qt += 1
                if qt >= limit:
                    escaped = True
                    break
            if escaped:
                break
        if not escaped and has_target:
            return True
    return False


@njit(cache=True)
def enterable(grid, ex, ey, ez, surr, occ_arr, emp_arr, mapping, disp, pat_dir):
    """A ekziston te pakten nje levizje e ligjshme qe e con nje kub ne qelizen bosh (ex,ey,ez)?"""
    for a in range(3):
        for i in range(16):
            sx = ex - disp[a, i, 0]; sy = ey - disp[a, i, 1]; sz = ez - disp[a, i, 2]
            if grid[sx, sy, sz] >= 0:
                continue
            j = try_move(grid, sx, sy, sz, 2 * a + pat_dir[i], surr, occ_arr, emp_arr, mapping)
            if j >= 0 and disp[a, j, 0] == disp[a, i, 0] and disp[a, j, 1] == disp[a, i, 1] and disp[a, j, 2] == disp[a, i, 2]:
                return True
    return False


@njit(cache=True)
def kills_entry(grid, tgrid, qx, qy, qz, surr, occ_arr, emp_arr, mapping, disp, pat_dir, rad=2):
    """Qeliza q sapo u mbush. A u be ndonje qelize bosh e synuar afer (rreze 2) e pahyrshme,
    nderkohe qe para mbushjes ishte e hyrshme?"""
    me = grid[qx, qy, qz]
    for dx in range(-rad, rad + 1):
        for dy in range(-rad, rad + 1):
            for dz in range(-rad, rad + 1):
                if rad == 1 and abs(dx) + abs(dy) + abs(dz) != 1:
                    continue
                ex = qx + dx; ey = qy + dy; ez = qz + dz
                if (dx == 0 and dy == 0 and dz == 0) or tgrid[ex, ey, ez] < 0 or grid[ex, ey, ez] >= 0:
                    continue
                if enterable(grid, ex, ey, ez, surr, occ_arr, emp_arr, mapping, disp, pat_dir):
                    continue
                grid[qx, qy, qz] = -1
                before = enterable(grid, ex, ey, ez, surr, occ_arr, emp_arr, mapping, disp, pat_dir)
                grid[qx, qy, qz] = me
                if before:
                    return True
    return False


# ------------------------------------------------------------------ solver
class Solver:
    def __init__(self, problem, root, slack=2, pocket_w=1.0, inside_pen=2, seed=0, noise=0.0, global_check=False, window=-1, priority=None, entry_check=False, entry_rad=2, pre_check=True):
        with open(f'{root}/problems/{problem}.json') as f:
            self.setup = json.load(f)
        path = f"{root}/{self.setup['path']}"
        self.init_pos = np.load(f'{path}/Initial_Config.npy').astype(np.int64)
        self.types = np.load(f'{path}/Initial_Cube_Types.npy').astype(np.int64)
        self.tpos = np.load(f'{path}/Target_Config.npy').astype(np.int64)
        self.ttypes = np.load(f'{path}/Target_Cube_Types.npy').astype(np.int64)
        self.n = len(self.init_pos)
        self.max_cmds = self.setup['max_cmds']
        self.ntypes = self.setup['num_cube_types']
        self.slack, self.pocket_w, self.inside_pen = slack, pocket_w, inside_pen
        self.rng = np.random.default_rng(seed)
        self.noise = noise
        self.global_check = global_check
        self.entry_check = entry_check
        self.entry_rad = entry_rad
        self.pre_check = pre_check
        self.use_rank = False
        self.window = window
        M = 14
        allp = np.vstack([self.init_pos, self.tpos])
        self.off = -allp.min(0) + M
        self.shape = tuple(int(v) for v in (allp.max(0) - allp.min(0) + 2 * M + 1))
        self.lo = 3
        self.tgrid = np.full(self.shape, -1, np.int64)
        self.tcell = self.tpos + self.off
        for p, t in zip(self.tcell, self.ttypes):
            self.tgrid[tuple(p)] = t
        size = int(np.prod(self.shape))
        self.dist = np.full((self.ntypes,) + self.shape, -1, np.int64)
        self.queue3 = np.zeros((size, 3), np.int64)
        self.queue4 = np.zeros((size, 4), np.int64)
        self.par = np.zeros(size, np.int64)
        self.pcmd = np.zeros(size, np.int64)
        self.seen = np.zeros(self.shape, np.int64)
        self.stamp = 0
        self.seal_check = True
        self.cavity_limit = 400
        self.reset_state()
        if window >= 0:
            self.compute_build_rank()
            if priority:
                # qelizat me perparesi: rank shume i larte -> ndertohen te parat
                top = int(self.rank_grid.max())
                for cell, level in priority.items():
                    if level == 0:
                        # ruaj rendin e zberthimit, por mbi te gjitha qelizat e tjera
                        self.rank_grid[cell] = top + 1 + self.rank_grid[cell]
                    else:
                        self.rank_grid[cell] = top + 1000 * level

    # ---------- gjendja
    def reset_state(self):
        self.pos = self.init_pos + self.off
        self.grid = np.full(self.shape, -1, np.int64)
        for i, p in enumerate(self.pos):
            self.grid[tuple(p)] = i
        self.cmds = []
        self.nc = int(sum(self.correct(i) for i in range(self.n)))

    def correct(self, i):
        return self.tgrid[tuple(self.pos[i])] == self.types[i]

    def snapshot(self):
        return (self.pos.copy(), self.grid.copy(), len(self.cmds), self.nc)

    def restore(self, snap):
        self.pos, self.grid = snap[0].copy(), snap[1].copy()
        del self.cmds[snap[2]:]
        self.nc = snap[3]

    def move_cube(self, i, cmd):
        x, y, z = self.pos[i]
        j = try_move(self.grid, x, y, z, cmd, surr, occ_arr, emp_arr, MAPPING)
        assert j >= 0, 'levizje e paligjshme'
        self.nc -= int(self.correct(i))
        self.grid[x, y, z] = -1
        self.pos[i] = self.pos[i] + disp[cmd // 2, j]
        self.grid[tuple(self.pos[i])] = i
        self.nc += int(self.correct(i))
        self.cmds.append((i, cmd))

    def fitness_of(self, C, L):
        F = 0.9 * C / self.n + 0.1 * (1 - L / self.max_cmds)
        F0 = self.setup['fitness_offset']
        return -(F - F0) / (1 - F0)

    def budget(self):
        return self.max_cmds - len(self.cmds)

    # ---------- ndihmese
    def empty_target_cells(self, t=None):
        occ = self.grid[self.tcell[:, 0], self.tcell[:, 1], self.tcell[:, 2]]
        m = occ < 0
        if t is not None:
            m &= self.tgrid[self.tcell[:, 0], self.tcell[:, 1], self.tcell[:, 2]] == t
        return self.tcell[m]

    def bfs_from(self, i, maxd):
        x, y, z = self.pos[i]
        self.grid[x, y, z] = -1
        qt = self.bfs_from_free(x, y, z, maxd)
        self.grid[x, y, z] = i
        return qt

    def bfs_from_free(self, x, y, z, maxd):
        self.stamp += 1
        return forward_bfs(self.grid, x, y, z, self.par, self.pcmd, self.seen, self.stamp, self.queue4,
                           self.lo, maxd, surr, occ_arr, emp_arr, MAPPING, disp)

    def path_to(self, k):
        path = []
        while self.par[k] >= 0:
            path.append(int(self.pcmd[k])); k = self.par[k]
        return path[::-1]

    def target_path(self, i, t, maxd):
        """Rruga e sakte e kubit i deri te synimi me i mire i llojit t (t=-1: qelize parkimi)."""
        x, y, z = self.pos[i]
        self.grid[x, y, z] = -1
        qt = self.bfs_from_free(x, y, z, maxd)
        k = best_target_in_bfs(self.grid, self.tgrid, t, self.queue4, qt,
                               self.slack if t >= 0 else 0, self.pocket_w if t >= 0 else 0.0)
        self._last_k = k
        self.grid[x, y, z] = i
        return None if k < 0 else self.path_to(k)

    def reachable_count(self):
        top = int(np.argmax(self.pos[:, 2]))
        sx, sy, sz = self.pos[top]
        cells = self.empty_target_cells()
        self.stamp += 1
        return count_reachable(self.grid, sx, sy, sz + 1, cells, self.par, self.pcmd, self.seen, self.stamp,
                               self.queue4, self.lo, surr, occ_arr, emp_arr, MAPPING, disp)

    def apply_path(self, i, path, check):
        """Apliko rrugen. Me check=True: refuzo nese mbushja krijon zgaver te mbyllur me synime bosh."""
        for cmd in path:
            self.move_cube(i, cmd)
        if check and self.seal_check:
            x, y, z = self.pos[i]
            rad = self.entry_rad
            self.stamp += 1
            if creates_cavity(self.grid, self.tgrid, x, y, z, self.seen, self.stamp, self.queue3, self.cavity_limit) or \
               (self.entry_check and kills_entry(self.grid, self.tgrid, x, y, z, surr, occ_arr, emp_arr, MAPPING, disp, PAT_DIR, rad)):
                self.restore(self._pre)
                return False
        return True

    def apply_path_checked(self, i, path):
        self._pre = self.snapshot()
        if self.global_check and self.seal_check:
            r0 = self.reachable_count()
            was_target = self.tgrid[tuple(self.pos[i])] >= 0
            if not self.apply_path(i, path, True):
                return False
            if self.reachable_count() < r0 - 1 + int(was_target):
                self.restore(self._pre)
                return False
            return True
        return self.apply_path(i, path, True)

    # ---------- renditja e ndertimit (zberthim virtual i synimit)
    def compute_build_rank(self, maxd=80):
        """Zberthen virtualisht formen e synuar: heq nje nga nje kubat qe mund te dalin jashte kutise.
        rank[qeliza] = indeksi i heqjes; heqja e fundit = ndertohet e para."""
        g = np.full(self.shape, -1, np.int64)
        P = self.tcell.copy()
        for k, p in enumerate(P):
            g[tuple(p)] = k
        lo_b = P.min(0); hi_b = P.max(0)
        alive = np.ones(len(P), bool)
        rank = np.full(len(P), -1, np.int64)
        idx = 0
        cent = P.mean(0)
        while alive.any():
            ids = np.where(alive)[0]
            sub = P[ids]
            gg = np.full(self.shape, -1, np.int64)
            for j, p in enumerate(sub):
                gg[tuple(p)] = j
            ap = articulation(sub, gg, len(sub))
            order = np.argsort(-np.abs(sub - cent).sum(1))   # me te largetit nga qendra se pari
            removed = False
            for j in order:
                if ap[j]:
                    continue
                x, y, z = sub[j]
                gg[x, y, z] = -1
                self.stamp += 1
                qt = forward_bfs(gg, x, y, z, self.par, self.pcmd, self.seen, self.stamp, self.queue4,
                                 self.lo, maxd, surr, occ_arr, emp_arr, MAPPING, disp)
                cells = self.queue4[:qt, :3]
                out = ((cells < lo_b) | (cells > hi_b)).any()
                gg[x, y, z] = j
                if out:
                    rank[ids[j]] = idx; idx += 1; alive[ids[j]] = False; removed = True
                    break
            if not removed:   # pjesa e mbetur nuk zberthehet: ndertohet e para
                rank[ids] = idx; break
        self.rank_grid = np.full(self.shape, -1, np.int64)
        for p, r in zip(self.tcell, rank):
            self.rank_grid[tuple(p)] = r
        self.use_rank = True

    def allowed_tgrid(self, window=None):
        """tgrid ku lejohen vetem synimet bosh me rank >= (rank_max_bosh - window)."""
        et = self.empty_target_cells()
        if not self.use_rank or len(et) == 0:
            return self.tgrid
        r = self.rank_grid[et[:, 0], et[:, 1], et[:, 2]]
        thr = r.max() - (self.window if window is None else window)
        tg = self.tgrid.copy()
        bad = et[r < thr]
        tg[bad[:, 0], bad[:, 1], bad[:, 2]] = -2
        return tg

    # ---------- hapat
    def fill_step(self, ap, max_try=25):
        if self.use_rank:
            # provo me dritare gjithnje me te gjere: se pari qelizat qe duhen ndertuar me heret
            for w in (self.window, self.window * 4 + 20):
                full = self.tgrid
                self.tgrid = self.allowed_tgrid(w)
                try:
                    ok = self._fill_step(ap, max_try)
                finally:
                    self.tgrid = full
                if ok:
                    return True
        return self._fill_step(ap, max_try)

    def _fill_step(self, ap, max_try=25):
        budget = self.budget()
        if budget <= 0:
            return False
        need = []
        for t in range(self.ntypes):
            cells = self.empty_target_cells(t)
            if len(cells):
                reverse_bfs(self.grid, cells, self.dist[t], self.queue3, self.lo,
                            surr, occ_arr, emp_arr, MAPPING, disp, PAT_DIR)
                need.append(t)
        if not need:
            return False
        cands = []
        for i in range(self.n):
            t = int(self.types[i])
            if ap[i] or self.correct(i) or t not in need:
                continue
            x, y, z = self.pos[i]
            self.grid[x, y, z] = -1
            best = 10**9
            for cmd in range(6):
                j = try_move(self.grid, x, y, z, cmd, surr, occ_arr, emp_arr, MAPPING)
                if j < 0:
                    continue
                q = self.pos[i] + disp[cmd // 2, j]
                d = self.dist[t][q[0], q[1], q[2]]
                if 0 <= d < best - 1:
                    best = d + 1
            self.grid[x, y, z] = i
            if best < 10**9 and best <= budget:
                inside = self.tgrid[x, y, z] >= 0
                cands.append((best + (self.inside_pen if inside else 0) + self.noise * self.rng.random(), i))
        cands.sort()
        for _, i in cands[:max_try]:
            path = self.target_path(i, int(self.types[i]), budget)
            if path is None or len(path) > budget:
                continue
            if self.entry_check and self.seal_check and self.pre_check:
                # kontroll i shpejte para levizjes: vendos kubin virtualisht ne destinacion
                k = self._last_k
                qx, qy, qz = self.queue4[k, 0], self.queue4[k, 1], self.queue4[k, 2]
                ox, oy, oz = self.pos[i]
                self.grid[ox, oy, oz] = -1; self.grid[qx, qy, qz] = i
                bad = kills_entry(self.grid, self.tgrid, qx, qy, qz, surr, occ_arr, emp_arr, MAPPING, disp, PAT_DIR, self.entry_rad)
                self.grid[qx, qy, qz] = -1; self.grid[ox, oy, oz] = i
                if bad:
                    continue
                saved = self.entry_check
                self.entry_check = False          # kontrolli u be; mbetet vetem ai i zgavrave
                ok = self.apply_path_checked(i, path)
                self.entry_check = saved
                if ok:
                    return True
                continue
            if self.apply_path_checked(i, path):
                return True
        return False

    def evict_step(self, ap):
        """Kub i llojit te gabuar ne nje qelize te synuar -> qelize parkimi (jo-synim)."""
        budget = self.budget()
        best = None
        for i in range(self.n):
            if ap[i] or self.correct(i) or self.tgrid[tuple(self.pos[i])] < 0:
                continue
            path = self.target_path(i, -1, min(budget, 40))
            if path is not None and (best is None or len(path) < len(best[1])):
                best = (i, path)
        if best is None:
            return False
        self.apply_path(best[0], best[1], False)
        return True

    def lookahead_gain(self, i, path, lookahead):
        C0 = self.nc
        snap = self.snapshot()
        self.apply_path(i, path, False)
        for _ in range(lookahead):
            if not self.fill_step(articulation(self.pos, self.grid, self.n), max_try=8):
                break
        res = (self.nc - C0, len(self.cmds) - snap[2])
        self.restore(snap)
        return res

    def relay_step(self, ap, lookahead=5, max_opts=40):
        """Kub i sakte -> synim tjeter i lire i te njejtit lloj, vetem me fitim neto pas shikimit perpara."""
        budget = self.budget()
        opts = []
        for i in range(self.n):
            if ap[i] or not self.correct(i):
                continue
            path = self.target_path(i, int(self.types[i]), min(budget, 30))
            if path is not None:
                opts.append((len(path), i, path))
        opts.sort()
        best = None
        for L, i, path in opts[:max_opts]:
            g, used = self.lookahead_gain(i, path, lookahead)
            if g > 0 and used <= budget and (best is None or g / used > best[0]):
                best = (g / used, i, path)
        if best is None:
            return False
        self.apply_path(best[1], best[2], False)
        return True

    def perturb_step(self, ap, maxd=12, max_dest=10, max_movers=40, lookahead=8):
        """Kub i gabuar -> qelize parkimi tjeter; vetem me fitim neto pas shikimit perpara."""
        budget = self.budget()
        wrong = [i for i in range(self.n) if not ap[i] and not self.correct(i)]
        trouble = [self.pos[i] for i in range(self.n) if not self.correct(i)] + list(self.empty_target_cells())
        near = []
        if trouble:
            T = np.array(trouble)
            for i in range(self.n):
                if ap[i] or not self.correct(i):
                    continue
                if np.abs(T - self.pos[i]).max(1).min() <= 2:
                    near.append(i)
        if len(wrong) > max_movers:
            wrong = list(self.rng.choice(wrong, max_movers, replace=False))
        if len(near) > max_movers:
            near = list(self.rng.choice(near, max_movers, replace=False))
        movers = wrong + near
        best = None
        for i in movers:
            qt = self.bfs_from(i, min(maxd, budget))
            ks = [k for k in range(1, qt) if self.tgrid[tuple(self.queue4[k, :3])] < 0]
            if len(ks) > max_dest:
                ks = list(self.rng.choice(ks, max_dest, replace=False))
            paths = [self.path_to(k) for k in ks]
            for path in paths:
                g, used = self.lookahead_gain(i, path, lookahead)
                if g > 0 and used <= budget and (best is None or g / used > best[0]):
                    best = (g / used, i, path)
        if best is None:
            return False
        self.apply_path(best[1], best[2], False)
        return True

    def step(self):
        if self.budget() <= 0:
            return False
        ap = articulation(self.pos, self.grid, self.n)
        if self.fill_step(ap):
            return True
        if self.evict_step(ap):
            return True
        if self.relay_step(ap):
            return True
        big = self.n > 1000
        if self.perturb_step(ap, max_movers=15 if big else 40, max_dest=6 if big else 10, lookahead=4 if big else 8):
            return True
        if self.seal_check:      # mjet i fundit: mbushje pa kontroll mbylljeje
            self.seal_check = False
            ok = self.fill_step(ap)
            self.seal_check = True
            return ok
        return False

    # ---------- cikli kryesor
    def solve(self, verbose=True, time_limit=1e9):
        t0 = time.time()
        it = 0
        best = (0.0, 0)
        while self.budget() > 0 and time.time() - t0 < time_limit:
            if not self.step():
                break
            it += 1
            f = self.fitness_of(self.nc, len(self.cmds))
            if f < best[0]:
                best = (f, len(self.cmds))
            if verbose and it % 100 == 0:
                print(f'  iter {it}: correct {self.nc}/{self.n}, cmds {len(self.cmds)}, fit {f:.4f}, {time.time()-t0:.0f}s', flush=True)
        if best[1] < len(self.cmds):   # mbaj prefiksin me te mire
            replay = self.cmds[:best[1]]
            self.reset_state()
            for i, c in replay:
                self.move_cube(i, c)
        return self.chromosome()

    def chromosome(self):
        x = []
        for i, c in self.cmds:
            x += [i, c]
        x.append(-1)
        return np.array(x, dtype=np.int64)


if __name__ == '__main__':
    problem, root = sys.argv[1], sys.argv[2]
    tl = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
    s = Solver(problem, root)
    x = s.solve(time_limit=tl)
    print(f'{problem}: correct {s.nc}/{s.n}, commands {len(s.cmds)}, internal fitness {s.fitness_of(s.nc, len(s.cmds)):.5f}')
    np.save(f'{problem}_x.npy', x)
