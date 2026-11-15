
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
    "Enterprise": (1472, 100000, "enterprise")
}

CHALLENGE = "spoc-3-programmable-cubes"


def evaluate_positions(positions, types, targets, target_types):
    correct = 0
    distance = 0.0

    for t in np.unique(types):
        current = positions[types == t]
        desired = targets[target_types == t]
        target_set = set(map(tuple, desired))

        correct += sum(tuple(p) in target_set for p in current)

        for p in current:
            distance += float(
                np.min(np.sum(np.abs(desired - p), axis=1))
            )

    return correct / len(positions), distance


def load_best(problem, udp):
    name = problem.lower()
    paths = [
        ROOT / f"best_{name}_v91.json",
        ROOT / f"best_{name}_v9.json",
        ROOT / f"best_{name}_v71.json",
        ROOT / f"best_{name}_v6.json"
    ]

    best_fitness = float("inf")
    best_x = None

    for path in paths:
        if not path.exists():
            continue

        with open(path) as f:
            data = json.load(f)

        x = np.asarray(data["chromosome"], dtype=int)
        fitness = float(udp.fitness(x)[0])

        if fitness < best_fitness:
            best_fitness = fitness
            best_x = x.copy()

    if best_x is None:
        raise RuntimeError("No previous solution found")

    return best_fitness, best_x


def save_best(problem, x, fitness, fraction):
    name = problem.lower()

    with open(ROOT / f"best_{name}_v91.json", "w") as f:
        json.dump({
            "problem": problem,
            "algorithm": "warm_start_target_guided_v91",
            "official_fitness": fitness,
            "cube_fraction": fraction,
            "chromosome": x.tolist()
        }, f, indent=2)

    with open(ROOT / f"submission_{name}_v91.json", "w") as f:
        json.dump([{
            "decisionVector": x.tolist(),
            "problem": name,
            "challenge": CHALLENGE,
            "name": f"Warm Start V9.1 - {problem}",
            "description": "Target-guided warm-start legal pivot search"
        }], f, indent=2)


def optimize(problem, steps=100, seed=42):
    rng = np.random.default_rng(seed)
    os.chdir(ESA)

    udp = programmable_cubes_UDP(problem)
    num_cubes, max_commands, _ = SCENARIOS[problem]

    best_fitness, best_x = load_best(problem, udp)

    initial = np.load(
        f"{udp.setup['path']}/Initial_Config.npy"
    )

    types = udp.initial_cube_types
    targets = udp.target_cube_positions
    target_types = udp.target_cube_types

    # Reconstruct the exact state reached by the best chromosome.
    cubes = ProgrammableCubes(initial)
    commands = best_x[:-1].tolist()

    for i in range(0, len(commands), 2):
        cubes.apply_single_update_step(
            int(commands[i]),
            int(commands[i + 1])
        )

    fraction, _ = evaluate_positions(
        cubes.cube_position, types, targets, target_types
    )

    save_best(problem, best_x, best_fitness, fraction)

    print(f"Starting fitness: {best_fitness:.8f}")
    print(f"Starting commands: {len(commands)//2}")

    for step in range(steps):
        if len(commands) // 2 >= max_commands:
            break

        candidates = []

        cube_ids = rng.permutation(num_cubes)[:min(100, num_cubes)]

        for cube_id in cube_ids:
            for move_id in rng.permutation(6):
                test = ProgrammableCubes(cubes.cube_position.copy())

                if test.apply_single_update_step(
                    int(cube_id), int(move_id)
                ) != 1:
                    continue

                candidate_fraction, distance = evaluate_positions(
                    test.cube_position,
                    types,
                    targets,
                    target_types
                )

                heuristic = candidate_fraction - 0.0001 * distance

                candidates.append((
                    heuristic,
                    int(cube_id),
                    int(move_id)
                ))

        if not candidates:
            print("No legal candidates found")
            break

        candidates.sort(reverse=True)
        top = candidates[:min(5, len(candidates))]

        choice = top[0] if rng.random() < 0.8 else top[
            int(rng.integers(len(top)))
        ]

        _, cube_id, move_id = choice

        cubes.apply_single_update_step(cube_id, move_id)
        commands.extend([cube_id, move_id])

        x = np.asarray(commands + [-1], dtype=int)
        fitness = float(udp.fitness(x)[0])

        if fitness < best_fitness:
            best_fitness = fitness
            best_x = x.copy()

            fraction, _ = evaluate_positions(
                cubes.cube_position, types, targets, target_types
            )

            save_best(problem, best_x, best_fitness, fraction)

            print(
                f"NEW BEST | step={step+1} | "
                f"fitness={fitness:.8f} | "
                f"correct={fraction:.2%} | "
                f"commands={len(commands)//2}",
                flush=True
            )

        if (step + 1) % 10 == 0:
            print(
                f"{problem} | {step+1}/{steps} | "
                f"best={best_fitness:.8f}",
                flush=True
            )

    print("\n========== FINAL ==========")
    print("Scenario:", problem)
    print("Best official fitness:", best_fitness)
    print("Commands:", (len(best_x)-1)//2)
    print("Saved:", ROOT / f"submission_{problem.lower()}_v91.json")


if __name__ == "__main__":
    problem = sys.argv[1] if len(sys.argv) > 1 else "ISS"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 100

    if problem not in SCENARIOS:
        raise ValueError("Unknown scenario")

    optimize(problem, steps)
