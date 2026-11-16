
import os
import sys
import json
import time
import numpy as np

from src.optimizer_v10 import (
    ROOT,
    ESA,
    SCENARIOS,
    CHALLENGE,
    ProgrammableCubes,
    programmable_cubes_UDP,
    validate_chromosome,
)


def save_result(problem, x, fitness):
    name = problem.lower()

    result = {
        "problem": problem,
        "algorithm": "legal_local_search_v12",
        "official_fitness": float(fitness),
        "chromosome": x.tolist()
    }

    with open(ROOT / f"best_{name}_v12.json", "w") as f:
        json.dump(result, f, indent=2)

    submission = [{
        "decisionVector": x.tolist(),
        "problem": name,
        "challenge": CHALLENGE,
        "name": f"Legal Local Search V12 - {problem}",
        "description": "Legal single-move mutation and deletion"
    }]

    with open(ROOT / f"submission_{name}_v12.json", "w") as f:
        json.dump(submission, f, indent=2)


def optimize_v12(problem="ISS", attempts=200, seed=42):
    rng = np.random.default_rng(seed)
    os.chdir(ESA)

    udp = programmable_cubes_UDP(problem)
    num_cubes, max_commands, _ = SCENARIOS[problem]

    initial = np.load(
        f"{udp.setup['path']}/Initial_Config.npy"
    )

    # Prefer the best available valid starting solution.
    sources = [
        ROOT / f"best_{problem.lower()}_v12.json",
        ROOT / f"best_{problem.lower()}_v11.json",
        ROOT / f"best_{problem.lower()}_clean.json",
    ]

    best_x = None
    best_fitness = float("inf")

    for path in sources:
        if not path.exists():
            continue

        with open(path) as f:
            data = json.load(f)

        x = np.asarray(data["chromosome"], dtype=int)

        if not validate_chromosome(
            initial, x, num_cubes, max_commands
        ):
            print("Skipping illegal solution:", path.name)
            continue

        fitness = float(udp.fitness(x)[0])

        if fitness < best_fitness:
            best_fitness = fitness
            best_x = x.copy()

    if best_x is None:
        raise RuntimeError("No valid starting solution found")

    print("Starting fitness:", best_fitness, flush=True)
    print("Starting commands:", (len(best_x) - 1) // 2, flush=True)

    # Save the validated starting solution immediately.
    save_result(problem, best_x, best_fitness)

    valid_candidates = 0
    invalid_candidates = 0
    improvements = 0
    started = time.time()

    for attempt in range(attempts):
        commands = best_x[:-1].reshape(-1, 2).copy()
        n = len(commands)

        if n == 0:
            break

        candidate = commands.tolist()

        # 35% deletion, 65% mutation.
        if rng.random() < 0.35:
            index = int(rng.integers(n))
            del candidate[index]
        else:
            index = int(rng.integers(n))

            cube_id = int(rng.integers(num_cubes))
            move_id = int(rng.integers(6))

            candidate[index] = [cube_id, move_id]

        candidate_x = np.asarray(
            [value for pair in candidate for value in pair] + [-1],
            dtype=int
        )

        # Check every command from the initial configuration.
        if not validate_chromosome(
            initial, candidate_x, num_cubes, max_commands
        ):
            invalid_candidates += 1
            continue

        valid_candidates += 1

        fitness = float(udp.fitness(candidate_x)[0])

        if fitness < best_fitness - 1e-12:
            best_fitness = fitness
            best_x = candidate_x.copy()
            improvements += 1

            save_result(problem, best_x, best_fitness)

            print(
                f"NEW BEST | attempt={attempt + 1} | "
                f"fitness={best_fitness:.10f} | "
                f"commands={(len(best_x)-1)//2}",
                flush=True
            )

        if (attempt + 1) % 25 == 0:
            print(
                f"Attempt {attempt + 1}/{attempts} | "
                f"valid={valid_candidates} | "
                f"invalid={invalid_candidates}",
                flush=True
            )

    verified = float(udp.fitness(best_x)[0])

    if not np.isclose(
        verified, best_fitness, rtol=0, atol=1e-10
    ):
        raise RuntimeError("Fitness verification failed")

    if not validate_chromosome(
        initial, best_x, num_cubes, max_commands
    ):
        raise RuntimeError("Final solution is illegal")

    save_result(problem, best_x, verified)

    print("\n========== V12 FINAL ==========")
    print("Scenario:", problem)
    print("Fitness:", verified)
    print("Commands:", (len(best_x) - 1) // 2)
    print("All moves legal:", True)
    print("Valid candidates:", valid_candidates)
    print("Invalid candidates:", invalid_candidates)
    print("Improvements:", improvements)
    print("Time (seconds):", round(time.time() - started, 2))


if __name__ == "__main__":
    problem = sys.argv[1] if len(sys.argv) > 1 else "ISS"
    attempts = int(sys.argv[2]) if len(sys.argv) > 2 else 200

    if problem not in SCENARIOS:
        raise ValueError("Unknown scenario")

    optimize_v12(problem, attempts)

def compare_cube_accuracy():
    problem = "ISS"
    os.chdir(ESA)

    udp = programmable_cubes_UDP(problem)

    initial = np.load(
        f"{udp.setup['path']}/Initial_Config.npy"
    )

    from src.optimizer_v10 import evaluate_positions

    for version in ["clean", "v12"]:
        path = ROOT / f"best_iss_{version}.json"

        with open(path) as f:
            data = json.load(f)

        x = np.asarray(data["chromosome"], dtype=int)
        cubes = ProgrammableCubes(initial.copy())

        for i in range(0, len(x) - 1, 2):
            result = cubes.apply_single_update_step(
                int(x[i]), int(x[i + 1])
            )

            if result != 1:
                raise RuntimeError(
                    f"Illegal command in {version}"
                )

        fraction, distance = evaluate_positions(
            cubes.cube_position,
            udp.initial_cube_types,
            udp.target_cube_positions,
            udp.target_cube_types
        )

        print(f"\nVersion: {version}")
        print("Correct cubes:", f"{fraction:.2%}")
        print("Distance:", distance)
        print("Commands:", (len(x) - 1) // 2)
        print("Official fitness:", float(udp.fitness(x)[0]))