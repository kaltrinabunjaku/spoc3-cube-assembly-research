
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


def load_best(problem, udp, num_cubes, max_commands):
    name = problem.lower()
    versions = ["v10", "v91", "v9", "v8", "v71", "v6"]
    best = None

    for version in versions:
        path = ROOT / f"best_{name}_{version}.json"

        if not path.exists():
            continue

        try:
            with open(path) as f:
                data = json.load(f)

            x = np.asarray(data["chromosome"], dtype=int)

            if x.ndim != 1 or len(x) % 2 != 1:
                continue

            if x[-1] != -1 or np.any(x[:-1] == -1):
                continue

            n = (len(x) - 1) // 2

            if n > max_commands:
                continue

            if np.any(x[:-1:2] < 0) or np.any(
                x[:-1:2] >= num_cubes
            ):
                continue

            if np.any(x[1:-1:2] < 0) or np.any(
                x[1:-1:2] >= 6
            ):
                continue

            fitness = float(udp.fitness(x)[0])

            if best is None or fitness < best[0]:
                best = (fitness, x.copy())

        except (OSError, ValueError, KeyError, TypeError) as e:
            print(f"Skipping {path.name}: {e}")

    if best is None:
        raise RuntimeError("No valid previous solution found")

    return best


def replay(initial, commands):
    cubes = ProgrammableCubes(initial.copy())

    for i in range(0, len(commands), 2):
        cubes.apply_single_update_step(
            int(commands[i]),
            int(commands[i + 1])
        )

    return cubes


def validate_chromosome(initial, chromosome, num_cubes, max_commands):
    x = np.asarray(chromosome, dtype=int)

    if x.ndim != 1 or len(x) % 2 != 1:
        return False

    if x[-1] != -1 or np.any(x[:-1] == -1):
        return False

    n = (len(x) - 1) // 2

    if n > max_commands:
        return False

    cubes = ProgrammableCubes(initial.copy())

    for i in range(n):
        cube_id = int(x[2 * i])
        move_id = int(x[2 * i + 1])

        if not (0 <= cube_id < num_cubes):
            return False

        if not (0 <= move_id < 6):
            return False

        if cubes.apply_single_update_step(cube_id, move_id) != 1:
            return False

    return True


def save_best(problem, x, fitness, fraction):
    name = problem.lower()

    result = {
        "problem": problem,
        "algorithm": "multistart_rollback_v10",
        "official_fitness": fitness,
        "cube_fraction": fraction,
        "chromosome": x.tolist()
    }

    with open(ROOT / f"best_{name}_v10.json", "w") as f:
        json.dump(result, f, indent=2)

    submission = [{
        "decisionVector": x.tolist(),
        "problem": name,
        "challenge": CHALLENGE,
        "name": f"Multi-start Rollback V10 - {problem}",
        "description": "Target-guided legal pivot optimization"
    }]

    with open(ROOT / f"submission_{name}_v10.json", "w") as f:
        json.dump(submission, f, indent=2)


def optimize(problem, restarts=10, steps=30, seed=42):
    rng = np.random.default_rng(seed)
    os.chdir(ESA)

    udp = programmable_cubes_UDP(problem)
    num_cubes, max_commands, _ = SCENARIOS[problem]

    initial = np.load(
        f"{udp.setup['path']}/Initial_Config.npy"
    )

    types = udp.initial_cube_types
    targets = udp.target_cube_positions
    target_types = udp.target_cube_types

    best_fitness, best_x = load_best(
        problem, udp, num_cubes, max_commands
    )

    best_cubes = replay(initial, best_x[:-1].tolist())
    best_fraction, _ = evaluate_positions(
        best_cubes.cube_position,
        types, targets, target_types
    )

    save_best(problem, best_x, best_fitness, best_fraction)

    print(f"Starting fitness: {best_fitness:.8f}")
    print(f"Starting commands: {(len(best_x)-1)//2}")

    for restart in range(restarts):
        # Start from the current global best.
        base_commands = best_x[:-1].tolist()
        base_count = len(base_commands) // 2

        # Roll back a random number of commands.
        rollback = min(
            base_count,
            int(rng.integers(5, 31))
        )

        keep_count = base_count - rollback
        commands = base_commands[:2 * keep_count]

        cubes = replay(initial, commands)

        print(
            f"\nRestart {restart+1}/{restarts} | "
            f"rollback={rollback} | "
            f"prefix={keep_count}",
            flush=True
        )

        for step in range(steps):
            if len(commands) // 2 >= max_commands:
                break

            candidates = []

            cube_ids = rng.permutation(num_cubes)[
                :min(80, num_cubes)
            ]

            for cube_id in cube_ids:
                for move_id in rng.permutation(6):
                    test = ProgrammableCubes(
                        cubes.cube_position.copy()
                    )

                    if test.apply_single_update_step(
                        int(cube_id), int(move_id)
                    ) != 1:
                        continue

                    fraction, distance = evaluate_positions(
                        test.cube_position,
                        types, targets, target_types
                    )

                    heuristic = fraction - 0.0001 * distance

                    candidates.append((
                        heuristic,
                        int(cube_id),
                        int(move_id)
                    ))

            if not candidates:
                break

            candidates.sort(reverse=True)

            top = candidates[:min(8, len(candidates))]

            # Explore more than one promising move.
            if rng.random() < 0.65:
                choice = top[0]
            else:
                choice = top[int(rng.integers(len(top)))]

            _, cube_id, move_id = choice

            applied = cubes.apply_single_update_step(
                cube_id, move_id
            )

            if applied != 1:
                raise RuntimeError("Selected move became illegal")

            commands.extend([cube_id, move_id])

            x = np.asarray(commands + [-1], dtype=int)
            fitness = float(udp.fitness(x)[0])

            if fitness < best_fitness:
                best_fitness = fitness
                best_x = x.copy()

                fraction, _ = evaluate_positions(
                    cubes.cube_position,
                    types, targets, target_types
                )

                best_fraction = fraction

                save_best(
                    problem,
                    best_x,
                    best_fitness,
                    best_fraction
                )

                print(
                    f"NEW BEST | restart={restart+1} | "
                    f"step={step+1} | "
                    f"fitness={fitness:.8f} | "
                    f"correct={fraction:.2%} | "
                    f"commands={len(commands)//2}",
                    flush=True
                )

        print(
            f"Completed restart {restart+1} | "
            f"global best={best_fitness:.8f}",
            flush=True
        )

    # Final verification using the official evaluator.
    verified_fitness = float(udp.fitness(best_x)[0])

    if not np.isclose(
        verified_fitness, best_fitness,
        rtol=0, atol=1e-10
    ):
        raise RuntimeError("Fitness verification failed")

    print("\n========== FINAL ==========")
    print("Scenario:", problem)
    print("Best official fitness:", verified_fitness)
    print("Correct cube fraction:", best_fraction)
    print("Commands:", (len(best_x)-1)//2)
    print(
        "Submission:",
        ROOT / f"submission_{problem.lower()}_v10.json"
    )


if __name__ == "__main__":
    problem = sys.argv[1] if len(sys.argv) > 1 else "ISS"
    restarts = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 30

    if problem not in SCENARIOS:
        raise ValueError("Unknown scenario")

    optimize(problem, restarts, steps)


def test_saved_solution():
    problem = "ISS"
    os.chdir(ESA)

    udp = programmable_cubes_UDP(problem)
    num_cubes, max_commands, _ = SCENARIOS[problem]

    initial = np.load(
        f"{udp.setup['path']}/Initial_Config.npy"
    )

    fitness, x = load_best(
        problem, udp, num_cubes, max_commands
    )

    valid = validate_chromosome(
        initial, x, num_cubes, max_commands
    )

    print("Scenario:", problem)
    print("Commands:", (len(x) - 1) // 2)
    print("Official fitness:", fitness)
    print("All moves legal:", valid)


def find_illegal_moves():
    problem = "ISS"
    os.chdir(ESA)

    udp = programmable_cubes_UDP(problem)
    num_cubes, max_commands, _ = SCENARIOS[problem]

    initial = np.load(
        f"{udp.setup['path']}/Initial_Config.npy"
    )

    fitness, x = load_best(
        problem, udp, num_cubes, max_commands
    )

    cubes = ProgrammableCubes(initial.copy())
    illegal = []

    for i in range((len(x) - 1) // 2):
        cube_id = int(x[2 * i])
        move_id = int(x[2 * i + 1])

        result = cubes.apply_single_update_step(
            cube_id, move_id
        )

        if result != 1:
            illegal.append((i + 1, cube_id, move_id))

    print("Total commands:", (len(x) - 1) // 2)
    print("Illegal commands:", len(illegal))
    print("Illegal move details:", illegal)

def clean_saved_solution():
    problem = "ISS"
    os.chdir(ESA)

    udp = programmable_cubes_UDP(problem)
    num_cubes, max_commands, _ = SCENARIOS[problem]

    initial = np.load(
        f"{udp.setup['path']}/Initial_Config.npy"
    )

    old_fitness, x = load_best(
        problem, udp, num_cubes, max_commands
    )

    cubes = ProgrammableCubes(initial.copy())
    clean_commands = []

    for i in range((len(x) - 1) // 2):
        cube_id = int(x[2 * i])
        move_id = int(x[2 * i + 1])

        if cubes.apply_single_update_step(cube_id, move_id) == 1:
            clean_commands.extend([cube_id, move_id])

    clean_x = np.asarray(clean_commands + [-1], dtype=int)

    new_fitness = float(udp.fitness(clean_x)[0])

    valid = validate_chromosome(
        initial, clean_x, num_cubes, max_commands
    )

    print("Old commands:", (len(x) - 1) // 2)
    print("New commands:", (len(clean_x) - 1) // 2)
    print("Old fitness:", old_fitness)
    print("New fitness:", new_fitness)
    print("All moves legal:", valid)

    if not valid:
        raise RuntimeError("Cleaned solution is not legal")

    if new_fitness > old_fitness + 1e-10:
        raise RuntimeError("Cleaned fitness became worse")

    path = ROOT / "best_iss_clean.json"

    with open(path, "w") as f:
        json.dump({
            "problem": problem,
            "official_fitness": new_fitness,
            "chromosome": clean_x.tolist()
        }, f, indent=2)

    print("Saved:", path)