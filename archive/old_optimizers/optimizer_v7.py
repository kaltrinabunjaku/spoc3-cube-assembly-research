
from pathlib import Path
from numba.typed import List
import os
import sys
import json
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ESA = ROOT / "esa_reference"
sys.path.insert(0, str(ESA))

from programmable_cubes_UDP import (
    programmable_cubes_UDP,
    ProgrammableCubes
)

SCENARIOS = {
    "ISS": (148, 6000, "iss"),
    "JWST": (643, 30000, "jwst"),
    "Enterprise": (1472, 100000, "enterprise"),
}

CHALLENGE = "spoc-3-programmable-cubes"


def clone_cubes(original):
    cloned = object.__new__(ProgrammableCubes)
    cloned.cube_position = original.cube_position.copy()
    cloned.moveset = original.moveset

    cloned.cube_neighbours = List()
    for x in original.cube_neighbours:
        cloned.cube_neighbours.append(x.copy())

    cloned.cube_surroundings = List()
    for x in original.cube_surroundings:
        cloned.cube_surroundings.append(x.copy())

    return cloned


def evaluate_state(positions, types, targets, target_types):
    correct = 0
    distance = 0.0

    for t in np.unique(types):
        current = positions[types == t]
        desired = targets[target_types == t]

        target_set = set(map(tuple, desired))
        correct += sum(tuple(p) in target_set for p in current)

        if len(desired):
            for p in current:
                distance += float(
                    np.min(np.sum(np.abs(desired - p), axis=1))
                )

    return correct / len(positions), distance


def heuristic(fraction, distance, commands, limit, n):
    return (
        0.9 * fraction
        - 0.12 * distance / max(n, 1)
        - 0.1 * commands / limit
    )


def load_previous(problem):
    paths = [
        ROOT / f"best_{problem.lower()}_v7.json",
        ROOT / f"best_{problem.lower()}_v6.json",
        ROOT / f"best_{problem.lower()}_v5.json",
    ]

    for path in paths:
        if path.exists():
            with open(path) as f:
                return np.array(json.load(f)["chromosome"], dtype=int)

    return None


def save_result(problem, chromosome, fitness, fraction):
    name = problem.lower()

    data = {
        "problem": problem,
        "algorithm": "target_guided_beam_search_v7",
        "official_fitness": fitness,
        "cube_fraction": fraction,
        "chromosome": chromosome.tolist()
    }

    path = ROOT / f"best_{name}_v7.json"
    temp = path.with_suffix(".tmp")

    with open(temp, "w") as f:
        json.dump(data, f, indent=2)

    temp.replace(path)

    submission = [{
        "decisionVector": chromosome.tolist(),
        "problem": name,
        "challenge": CHALLENGE,
        "name": f"Target Guided Beam Search - {problem}",
        "description": "Beam search with legal cube pivots"
    }]

    with open(ROOT / f"submission_{name}_v7.json", "w") as f:
        json.dump(submission, f, indent=2)


def optimize(problem, steps=300, beam_width=4,
             trials=60, seed=42):

    rng = np.random.default_rng(seed)
    os.chdir(ESA)

    udp = programmable_cubes_UDP(problem)
    n, limit, _ = SCENARIOS[problem]

    initial = np.load(
        f"{udp.setup['path']}/Initial_Config.npy"
    )

    types = udp.initial_cube_types
    targets = udp.target_cube_positions
    target_types = udp.target_cube_types

    initial_cubes = ProgrammableCubes(initial)

    # Each state: (heuristic, ensemble, command pairs)
    fraction, distance = evaluate_state(
        initial, types, targets, target_types
    )

    beam = [(
        heuristic(fraction, distance, 0, limit, n),
        initial_cubes,
        []
    )]

    best_fitness = float("inf")
    best_x = None
    best_fraction = 0.0

    previous = load_previous(problem)

    if previous is not None:
        best_fitness = float(udp.fitness(previous)[0])
        best_x = previous.copy()

        print(
            f"Loaded previous fitness: {best_fitness:.8f}",
            flush=True
        )

    visited = set()

    for step in range(min(steps, limit)):
        candidates = []

        for _, cubes, commands in beam:
            choices = rng.permutation(n)[:min(trials, n)]

            for cube_id in choices:
                for move_id in rng.permutation(6):
                    trial = clone_cubes(cubes)

                    legal = trial.apply_single_update_step(
                        int(cube_id), int(move_id)
                    )

                    if legal != 1:
                        continue

                    key = trial.cube_position.tobytes()

                    if key in visited:
                        continue

                    visited.add(key)

                    new_commands = commands + [
                        int(cube_id), int(move_id)
                    ]

                    frac, dist = evaluate_state(
                        trial.cube_position,
                        types, targets, target_types
                    )

                    h = heuristic(
                        frac, dist,
                        len(new_commands)//2,
                        limit, n
                    )

                    candidates.append((
                        h, trial, new_commands, frac
                    ))

        if not candidates:
            print("No new legal states.")
            break

        candidates.sort(key=lambda x: x[0], reverse=True)

        beam = [
            (h, cubes, commands)
            for h, cubes, commands, _ in candidates[:beam_width]
        ]

        # Evaluate the strongest candidate with official fitness.
        for h, cubes, commands, frac in candidates[:beam_width]:
            x = np.array(commands + [-1], dtype=int)
            fitness = float(udp.fitness(x)[0])

            if fitness < best_fitness - 1e-12:
                best_fitness = fitness
                best_x = x.copy()
                best_fraction = frac

                save_result(
                    problem, best_x,
                    best_fitness, best_fraction
                )

                print(
                    f"NEW BEST | step={step+1} "
                    f"| fitness={best_fitness:.8f} "
                    f"| correct={frac:.2%} "
                    f"| commands={len(commands)//2}",
                    flush=True
                )

        if (step + 1) % 25 == 0:
            print(
                f"{problem} | {step+1}/{steps} "
                f"| best={best_fitness:.8f}",
                flush=True
            )

    print("\n========== FINAL ==========")
    print("Scenario:", problem)
    print("Best fitness:", best_fitness)

    if best_x is not None:
        print("Commands:", (len(best_x)-1)//2)
    print("===========================")


if __name__ == "__main__":
    problem = sys.argv[1] if len(sys.argv) > 1 else "ISS"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 300

    if problem not in SCENARIOS:
        raise ValueError("Unknown scenario")

    optimize(problem, steps)
