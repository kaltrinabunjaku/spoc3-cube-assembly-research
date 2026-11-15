
from pathlib import Path
import os
import sys
import json
import heapq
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
        correct += sum(tuple(p) in target_set for p in current)

        if len(desired):
            for p in current:
                distance += float(
                    np.min(np.sum(np.abs(desired - p), axis=1))
                )

    return correct / len(positions), distance


def state_key(positions):
    return positions.tobytes()


def load_previous(problem, udp):
    name = problem.lower()
    candidates = []

    for version in ["v8", "v71", "v7", "v6", "v5", "v4", "v3"]:
        path = ROOT / f"best_{name}_{version}.json"

        if not path.exists():
            continue

        try:
            with open(path) as f:
                data = json.load(f)

            x = np.asarray(data["chromosome"], dtype=int)

            if len(x) % 2 != 1 or x[-1] != -1:
                continue

            fitness = float(udp.fitness(x)[0])
            candidates.append((fitness, x))
        except (KeyError, ValueError, TypeError, IndexError) as e:
            print(f"Skipping {path.name}: {e}")

    if not candidates:
        return float(udp.fitness(np.array([-1], dtype=int))[0]), np.array([-1], dtype=int)

    return min(candidates, key=lambda item: item[0])


def save_best(problem, chromosome, fitness, fraction):
    name = problem.lower()

    data = {
        "problem": problem,
        "algorithm": "target_guided_beam_search_v9",
        "official_fitness": fitness,
        "cube_fraction": fraction,
        "chromosome": chromosome.tolist()
    }

    with open(ROOT / f"best_{name}_v9.json", "w") as f:
        json.dump(data, f, indent=2)

    submission = [{
        "decisionVector": chromosome.tolist(),
        "problem": name,
        "challenge": CHALLENGE,
        "name": f"Target Guided Beam Search V9 - {problem}",
        "description": "Beam search with legal pivot moves and target-aware heuristic"
    }]

    with open(ROOT / f"submission_{name}_v9.json", "w") as f:
        json.dump(submission, f, indent=2)


def optimize(problem, steps=100, beam_width=4, trials=60, seed=42):
    rng = np.random.default_rng(seed)
    os.chdir(ESA)

    udp = programmable_cubes_UDP(problem)
    num_cubes, max_commands, _ = SCENARIOS[problem]

    initial = np.load(f"{udp.setup['path']}/Initial_Config.npy")

    types = udp.initial_cube_types
    targets = udp.target_cube_positions
    target_types = udp.target_cube_types

    best_fitness, best_x = load_previous(problem, udp)
    best_positions = udp.final_cube_positions.copy()

    best_fraction, _ = evaluate_positions(
        best_positions, types, targets, target_types
    )

    print(f"Loaded best fitness: {best_fitness:.8f}", flush=True)
    print(f"Starting commands: {(len(best_x)-1)//2}", flush=True)

    save_best(problem, best_x, best_fitness, best_fraction)

    # Each beam entry: (positions, command sequence, heuristic)
    initial_fraction, initial_distance = evaluate_positions(
        initial, types, targets, target_types
    )

    beam = [(initial.copy(), [], initial_fraction - 0.0001 * initial_distance)]
    visited = {state_key(initial)}

    for step in range(steps):
        candidates = []

        for positions, commands, _ in beam:
            if len(commands) // 2 >= max_commands:
                continue

            cube_ids = rng.permutation(num_cubes)[:min(trials, num_cubes)]

            for cube_id in cube_ids:
                for move_id in rng.permutation(6):
                    cubes = ProgrammableCubes(positions.copy())

                    if cubes.apply_single_update_step(
                        int(cube_id), int(move_id)
                    ) != 1:
                        continue

                    new_positions = cubes.cube_position.copy()
                    key = state_key(new_positions)

                    if key in visited:
                        continue

                    visited.add(key)

                    new_commands = commands + [
                        int(cube_id), int(move_id)
                    ]

                    fraction, distance = evaluate_positions(
                        new_positions, types, targets, target_types
                    )

                    heuristic = fraction - 0.0001 * distance

                    candidates.append((
                        heuristic,
                        new_positions,
                        new_commands,
                        fraction
                    ))

        if not candidates:
            print("No new configurations found.")
            break

        # Keep the best candidate states.
        top = heapq.nlargest(
            beam_width,
            candidates,
            key=lambda item: item[0]
        )

        beam = [
            (positions, commands, heuristic)
            for heuristic, positions, commands, fraction in top
        ]

        # Verify promising states with official ESA fitness.
        for heuristic, positions, commands, fraction in top:
            x = np.asarray(commands + [-1], dtype=int)
            fitness = float(udp.fitness(x)[0])

            if fitness < best_fitness:
                best_fitness = fitness
                best_x = x.copy()
                best_fraction = fraction

                save_best(
                    problem,
                    best_x,
                    best_fitness,
                    best_fraction
                )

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
                f"best={best_fitness:.8f} | "
                f"visited={len(visited)}",
                flush=True
            )

    print("\n========== FINAL ==========")
    print("Scenario:", problem)
    print("Best official fitness:", best_fitness)
    print("Correct cube fraction:", best_fraction)
    print("Commands:", (len(best_x)-1)//2)
    print("Submission:", ROOT / f"submission_{problem.lower()}_v9.json")


if __name__ == "__main__":
    problem = sys.argv[1] if len(sys.argv) > 1 else "ISS"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 100

    if problem not in SCENARIOS:
        raise ValueError("Unknown scenario")

    optimize(problem, steps)
