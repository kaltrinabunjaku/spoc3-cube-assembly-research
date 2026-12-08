#!/bin/bash
# Zona problematike (kutia rreth qelizave te keqija + MARG) ndertohet e para, rreptesisht sipas rendit
# te zberthimit (dritare W); pastaj germim -> rindertim -> krater.
P=$1; SD=$2; MARG=$3; W=$4; T=tmp4_${P}_${SD}.npy
python3 -u -c "
import numpy as np
from solver import Solver
R='$SPOC3_DIR'
b=Solver('$P',R); x=np.load('${P}_x.npy')
for k in range(len(x)//2): b.move_cube(int(x[2*k]),int(x[2*k+1]))
bad=[c for c in b.empty_target_cells()]+[b.pos[i] for i in range(b.n) if not b.correct(i) and b.tgrid[tuple(b.pos[i])]>=0]
B=np.array(bad); lo=B.min(0)-$MARG; hi=B.max(0)+$MARG
prio={tuple(int(v) for v in c):0 for c in b.tcell if (c>=lo).all() and (c<=hi).all()}
s=Solver('$P',R,slack=2,pocket_w=3.0,inside_pen=0,seed=$SD,noise=1.0,window=$W,entry_check=True,priority=prio)
xx=s.solve(verbose=False,time_limit=500); np.save('$T',xx)
print('seed $SD marg $MARG w $W zona=%d solve: C=%d'%(len(prio),s.nc),flush=True)"
IN=$T OUT=$T python3 -u excavate.py $P 300 deep $SD > /dev/null
IN=$T OUT=$T python3 -u rebuild.py $P 300 $SD > /dev/null
IN=$T OUT=$T python3 -u crater.py $P 300 $SD 80 > /dev/null
python3 -c "
import numpy as np; from solver import Solver
s=Solver('$P','$SPOC3_DIR'); x=np.load('$T')
for k in range(len(x)//2): s.move_cube(int(x[2*k]),int(x[2*k+1]))
print('seed $SD marg $MARG w $W FINAL: C=%d f=%.5f'%(s.nc,s.fitness_of(s.nc,len(s.cmds))),flush=True)"
