from pathlib import Path
import os
import sys
import json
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

def optimize_v11(problem="ISS", attempts=300, seed=42):
    rng = np.random.default_rng(seed)
    os.chdir(ESA)

    udp = programmable_cubes_UDP(problem)
    num_cubes, max_commands, _ = SCENARIOS[problem]

    initial = np.load(
        f"{udp.setup['path']}/Initial_Config.npy"
    )

    source = ROOT / f"best_{problem.lower()}_clean.json"

    if not source.exists():
        raise FileNotFoundError(source)

    with open(source) as f:
        data = json.load(f)

    best_x = np.asarray(data["chromosome"], dtype=int)

    if not validate_chromosome(
        initial, best_x, num_cubes, max_commands
    ):
        raise RuntimeError("Starting solution is not legal")

    best_fitness = float(udp.fitness(best_x)[0])

    print("Starting fitness:", best_fitness, flush=True)
    print("Starting commands:", (len(best_x) - 1) // 2, flush=True)

    best_commands = best_x[:-1].reshape(-1, 2).copy()
    invalid_candidates = 0
    valid_candidates = 0

    for attempt in range(attempts):
        n = len(best_commands)

        if n < 2:
            break

        # Choose a random segment anywhere in the sequence.
        start = int(rng.integers(0, n))
        length = int(rng.integers(1, min(12, n - start) + 1))
        end = start + length

        # Replay the prefix to obtain the correct state.
        cubes = ProgrammableCubes(initial.copy())

        for cube_id, move_id in best_commands[:start]:
            result = cubes.apply_single_update_step(
                int(cube_id), int(move_id)
            )

            if result != 1:
                raise RuntimeError("Illegal move in best prefix")

        replacement = []

        # Generate a new legal segment.
        for _ in range(length):
            legal_moves = []

            for cube_id in rng.permutation(num_cubes)[:min(60, num_cubes)]:
                for move_id in rng.permutation(6):
                    test = ProgrammableCubes(
                        cubes.cube_position.copy()
                    )

                    if test.apply_single_update_step(
                        int(cube_id), int(move_id)
                    ) == 1:
                        legal_moves.append(
                            (int(cube_id), int(move_id))
                        )

            if not legal_moves:
                break

            cube_id, move_id = legal_moves[
                int(rng.integers(len(legal_moves)))
            ]

            cubes.apply_single_update_step(cube_id, move_id)
            replacement.append([cube_id, move_id])

        candidate_commands = (
            best_commands[:start].tolist()
            + replacement
            + best_commands[end:].tolist()
        )

        if len(candidate_commands) > max_commands:
            continue

        candidate_x = np.asarray(
            np.asarray(candidate_commands, dtype=int).flatten().tolist()
            + [-1],
            dtype=int
        )

        # Validate the entire sequence, including its suffix.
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
            best_commands = best_x[:-1].reshape(-1, 2).copy()

            print(
                f"NEW BEST | attempt={attempt + 1} | "
                f"fitness={best_fitness:.10f} | "
                f"commands={len(best_commands)}",
                flush=True
            )

            save_result(problem, best_x, best_fitness)

        if (attempt + 1) % 25 == 0:
            print(
                f"Attempt {attempt + 1}/{attempts} | "
                f"best={best_fitness:.10f}",
                flush=True
            )

    verified = float(udp.fitness(best_x)[0])

    if not np.isclose(verified, best_fitness, rtol=0, atol=1e-10):
        raise RuntimeError("Final fitness verification failed")

    if not validate_chromosome(
        initial, best_x, num_cubes, max_commands
    ):
        raise RuntimeError("Final chromosome is not legal")

    save_result(problem, best_x, verified)

    print("\n========== V11 FINAL ==========")
    print("Scenario:", problem)
    print("Fitness:", verified)
    print("Commands:", (len(best_x) - 1) // 2)
    print("All moves legal:", True)
    print("Valid candidates:", valid_candidates)
    print("Invalid candidates:", invalid_candidates)


def save_result(problem, x, fitness):
    name = problem.lower()

    result = {
        "problem": problem,
        "algorithm": "segment_optimization_v11",
        "official_fitness": fitness,
        "chromosome": x.tolist()
    }

    with open(ROOT / f"best_{name}_v11.json", "w") as f:
        json.dump(result, f, indent=2)

    submission = [{
        "decisionVector": x.tolist(),
        "problem": name,
        "challenge": CHALLENGE,
        "name": f"Segment Optimization V11 - {problem}",
        "description": "Connectivity-safe segment optimization"
    }]

    with open(ROOT / f"submission_{name}_v11.json", "w") as f:
        json.dump(submission, f, indent=2)


if __name__ == "__main__":
    problem = sys.argv[1] if len(sys.argv) > 1 else "ISS"
    attempts = int(sys.argv[2]) if len(sys.argv) > 2 else 300

    optimize_v11(problem, attempts)