
from pathlib import Path
import sys
import os
import copy
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ESA = ROOT / "esa_reference"

sys.path.insert(0, str(ESA))
os.chdir(ESA)

from programmable_cubes_UDP import (
    programmable_cubes_UDP,
    ProgrammableCubes
)

udp = programmable_cubes_UDP("ISS")

initial = np.load(
    f"{udp.setup['path']}/Initial_Config.npy"
)

original = ProgrammableCubes(initial)
from numba.typed import List

def clone_cubes(original):
    cloned = object.__new__(ProgrammableCubes)

    cloned.cube_position = original.cube_position.copy()
    cloned.moveset = original.moveset

    cloned.cube_neighbours = List()
    for neighbours in original.cube_neighbours:
        cloned.cube_neighbours.append(neighbours.copy())

    cloned.cube_surroundings = List()
    for surroundings in original.cube_surroundings:
        cloned.cube_surroundings.append(surroundings.copy())

    return cloned


cloned = clone_cubes(original)

print("Positions equal:",
      np.array_equal(
          original.cube_position,
          cloned.cube_position
      ))

print("Positions independent:",
      not np.shares_memory(
          original.cube_position,
          cloned.cube_position
      ))

print("Neighbour structures independent:",
      original.cube_neighbours is not cloned.cube_neighbours)

print("Surrounding structures independent:",
      original.cube_surroundings is not cloned.cube_surroundings)

# Verify that a legal move on the clone
# does not change the original ensemble.
before = original.cube_position.copy()
found = False

for cube_id in range(len(initial)):
    for move_id in range(6):
        trial = clone_cubes(original)

        if trial.apply_single_update_step(
            cube_id, move_id
        ) == 1:
            found = True

            print("Legal move found:", cube_id, move_id)
            print("Original unchanged:",
                  np.array_equal(
                      before,
                      original.cube_position
                  ))
            break

    if found:
        break

print("Found legal move:", found)
