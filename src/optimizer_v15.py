
import os
import sys
import json
import time
import numpy as np

from src.optimizer_v10 import (
    ROOT, ESA, SCENARIOS, CHALLENGE,
    ProgrammableCubes, programmable_cubes_UDP,
    evaluate_positions
)


def validate_commands(initial, commands):
    cubes = ProgrammableCubes(initial.copy())

    for cube_id, move_id in commands:
        if cubes.apply_single_update_step(
            int(cube_id), int(move_id)
        ) != 1:
            return False, None

    return True, cubes


def save_result(problem, x, fitness, fraction):
    name = problem.lower()

    with open(ROOT / f"best_{name}_v15.json", "w") as f:
        json.dump({
            "problem": problem,
            "algorithm": "segment_search_v15",
            "official_fitness": float(fitness),
            "cube_fraction": float(fraction),
            "chromosome": x.tolist()
        }, f, indent=2)

    with open(
        ROOT / f"submission_{name}_v15.json", "w"
    ) as f:
        json.dump([{
            "decisionVector": x.tolist(),
            "problem": name,
            "challenge": CHALLENGE,
            "name": f"Segment Search V15 - {problem}",
            "description": "Fully validated segment mutations"
        }], f, indent=2)


def optimize_v15(problem="ISS", attempts=2000, seed=42):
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

    sources = [
        ROOT / f"best_{problem.lower()}_v15.json",
        ROOT / f"best_{problem.lower()}_v14.json",
        ROOT / f"best_{problem.lower()}_v13.json",
    ]

    best_x = None
    best_fitness = float("inf")
    best_cubes = None

    for path in sources:
        if not path.exists():
            continue

        with open(path) as f:
            data = json.load(f)

        x = np.asarray(data["chromosome"], dtype=int)

        if (
            x.ndim != 1 or len(x) % 2 != 1
            or x[-1] != -1
            or np.any(x[:-1] == -1)
            or (len(x) - 1) // 2 > max_commands
            or np.any(x[:-1:2] < 0)
            or np.any(x[:-1:2] >= num_cubes)
            or np.any(x[1:-1:2] < 0)
            or np.any(x[1:-1:2] >= 6)
        ):
            continue

        commands = x[:-1].reshape(-1, 2).tolist()
        valid, cubes = validate_commands(initial, commands)

        if not valid:
            continue

        fitness = float(udp.fitness(x)[0])

        if fitness < best_fitness:
            best_x = x.copy()
            best_fitness = fitness
            best_cubes = cubes

    if best_x is None:
        raise RuntimeError("No legal starting solution found")

    best_fraction, _ = evaluate_positions(
        best_cubes.cube_position,
        types, targets, target_types
    )

    save_result(problem, best_x, best_fitness, best_fraction)

    print("Starting fitness:", best_fitness, flush=True)
    print("Starting correct:", f"{best_fraction:.2%}", flush=True)
    print("Starting commands:", (len(best_x)-1)//2, flush=True)

    valid_count = 0
    invalid_count = 0
    improvements = 0
    start_time = time.time()

    for attempt in range(attempts):
        base = best_x[:-1].reshape(-1, 2).tolist()
        n = len(base)

        if n == 0:
            break

        start = int(rng.integers(n))
        length = int(rng.integers(1, min(6, n-start) + 1))
        end = start + length

        # Replay the prefix to obtain the actual intermediate state.
        prefix_valid, prefix_cubes = validate_commands(
            initial, base[:start]
        )

        if not prefix_valid:
            raise RuntimeError("Best prefix became illegal")

        replacement = []

        # Sometimes delete; otherwise generate a legal replacement.
        if rng.random() >= 0.30:
            count = int(rng.integers(1, length + 3))

            for _ in range(count):
                legal = []

                for cube_id in rng.permutation(num_cubes)[:35]:
                    for move_id in rng.permutation(6):
                        test = ProgrammableCubes(
                            prefix_cubes.cube_position.copy()
                        )

                        if test.apply_single_update_step(
                            int(cube_id), int(move_id)
                        ) == 1:
                            legal.append((int(cube_id), int(move_id)))

                if not legal:
                    break

                cube_id, move_id = legal[
                    int(rng.integers(len(legal)))
                ]

                if prefix_cubes.apply_single_update_step(
                    cube_id, move_id
                ) != 1:
                    raise RuntimeError("Unexpected illegal move")

                replacement.append([cube_id, move_id])

        candidate = base[:start] + replacement + base[end:]

        if len(candidate) > max_commands:
            invalid_count += 1
            continue

        valid, cubes = validate_commands(initial, candidate)

        if not valid:
            invalid_count += 1
            continue

        valid_count += 1

        x = np.asarray(
            [v for pair in candidate for v in pair] + [-1],
            dtype=int
        )

        fitness = float(udp.fitness(x)[0])

        if fitness < best_fitness - 1e-12:
            best_fitness = fitness
            best_x = x.copy()
            improvements += 1

            best_fraction, _ = evaluate_positions(
                cubes.cube_position,
                types, targets, target_types
            )

            save_result(
                problem, best_x,
                best_fitness, best_fraction
            )

            print(
                f"NEW BEST | attempt={attempt+1} | "
                f"fitness={fitness:.10f} | "
                f"correct={best_fraction:.2%} | "
                f"commands={len(candidate)}",
                flush=True
            )

        if (attempt + 1) % 100 == 0:
            print(
                f"Attempt {attempt+1}/{attempts} | "
                f"valid={valid_count} | "
                f"invalid={invalid_count}",
                flush=True
            )

    final_commands = best_x[:-1].reshape(-1, 2).tolist()
    valid, final_cubes = validate_commands(
        initial, final_commands
    )

    if not valid:
        raise RuntimeError("Final solution is illegal")

    verified = float(udp.fitness(best_x)[0])

    if not np.isclose(
        verified, best_fitness, rtol=0, atol=1e-10
    ):
        raise RuntimeError("Fitness verification failed")

    print("\n========== V15 FINAL ==========")
    print("Scenario:", problem)
    print("Fitness:", verified)
    print("Correct cubes:", f"{best_fraction:.2%}")
    print("Commands:", len(final_commands))
    print("All moves legal:", valid)
    print("Valid candidates:", valid_count)
    print("Invalid candidates:", invalid_count)
    print("Improvements:", improvements)
    print("Time (seconds):", round(time.time()-start_time, 2))


if __name__ == "__main__":
    problem = sys.argv[1] if len(sys.argv) > 1 else "ISS"
    attempts = int(sys.argv[2]) if len(sys.argv) > 2 else 2000

    if problem not in SCENARIOS:
        raise ValueError("Unknown scenario")

    optimize_v15(problem, attempts)
