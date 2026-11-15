
from pathlib import Path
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


def evaluate_positions(positions, types, targets, target_types):
    correct = 0
    distance = 0.0

    for t in np.unique(types):
        current = positions[types == t]
        desired = targets[target_types == t]

        target_set = set(map(tuple, desired))
        correct += sum(
            tuple(p) in target_set for p in current
        )

        if len(desired):
            for p in current:
                d = np.sum(np.abs(desired - p), axis=1)
                distance += float(np.min(d))

    fraction = correct / len(positions)
    return fraction, distance


def find_moves(cubes, rng, max_trials=120):
    n = len(cubes.cube_position)
    choices = rng.permutation(n)[:min(n, max_trials)]

    for cube_id in choices:
        for move_id in rng.permutation(6):
            yield int(cube_id), int(move_id)


def save_result(problem, chromosome, fitness, fraction):
    name = problem.lower()

    result = {
        "problem": problem,
        "algorithm": "target_guided_v6",
        "official_fitness": fitness,
        "cube_fraction": fraction,
        "chromosome": chromosome.tolist()
    }

    with open(ROOT / f"best_{name}_v6.json", "w") as f:
        json.dump(result, f, indent=2)

    submission = [{
        "decisionVector": chromosome.tolist(),
        "problem": name,
        "challenge": CHALLENGE,
        "name": f"Target Guided V6 - {problem}",
        "description": "Target-guided legal pivot search"
    }]

    with open(ROOT / f"submission_{name}_v6.json", "w") as f:
        json.dump(submission, f, indent=2)


def optimize(problem, steps=500, seed=42):
    rng = np.random.default_rng(seed)
    os.chdir(ESA)

    udp = programmable_cubes_UDP(problem)
    num_cubes, max_commands, _ = SCENARIOS[problem]

    initial = np.load(
        f"{udp.setup['path']}/Initial_Config.npy"
    )

    cubes = ProgrammableCubes(initial)

    types = udp.initial_cube_types
    targets = udp.target_cube_positions
    target_types = udp.target_cube_types

    chromosome = []
    best_chromosome = np.array([-1], dtype=int)
    best_fitness = float("inf")
    best_fraction = 0.0

    for step in range(min(steps, max_commands)):
        candidates = []

        for cube_id, move_id in find_moves(cubes, rng):
            # Test move on a separate ensemble.
            test = ProgrammableCubes(cubes.cube_position.copy())

            legal = test.apply_single_update_step(
                cube_id, move_id
            )

            if legal != 1:
                continue

            fraction, distance = evaluate_positions(
                test.cube_position,
                types,
                targets,
                target_types
            )

            # Prioritize matching cubes and reducing distance.
            heuristic = fraction - 0.0001 * distance

            candidates.append((
                heuristic,
                cube_id,
                move_id
            ))

        if not candidates:
            print("No legal candidates found.")
            break

        candidates.sort(reverse=True)

        # Mostly exploit the strongest candidate;
        # occasionally explore another promising move.
        top = candidates[:min(5, len(candidates))]
        choice = top[0] if rng.random() < 0.85 else top[
            int(rng.integers(len(top)))
        ]

        _, cube_id, move_id = choice

        applied = cubes.apply_single_update_step(
            cube_id, move_id
        )

        if applied != 1:
            raise RuntimeError("Selected move became illegal")

        chromosome.extend([cube_id, move_id])
        x = np.array(chromosome + [-1], dtype=int)

        # Evaluate with the official ESA fitness.
        fitness = float(udp.fitness(x)[0])

        fraction, _ = evaluate_positions(
            cubes.cube_position,
            types,
            targets,
            target_types
        )

        if fitness < best_fitness:
            best_fitness = fitness
            best_fraction = fraction
            best_chromosome = x.copy()

            save_result(
                problem,
                best_chromosome,
                best_fitness,
                best_fraction
            )

            print(
                f"Step {step+1} | "
                f"fitness={fitness:.8f} | "
                f"correct={fraction:.2%}",
                flush=True
            )

        if (step + 1) % 25 == 0:
            print(
                f"Progress: {step+1}/{steps} | "
                f"best={best_fitness:.8f}",
                flush=True
            )

    print("\n===== FINAL =====")
    print("Scenario:", problem)
    print("Best official fitness:", best_fitness)
    print("Correct cube fraction:", best_fraction)
    print("Commands:", (len(best_chromosome)-1)//2)


if __name__ == "__main__":
    problem = sys.argv[1] if len(sys.argv) > 1 else "ISS"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 500

    if problem not in SCENARIOS:
        raise ValueError("Unknown scenario")

    optimize(problem, steps)
