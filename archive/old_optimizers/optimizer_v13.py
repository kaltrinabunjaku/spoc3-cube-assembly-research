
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
    evaluate_positions,
    validate_chromosome,
)


def save_result(problem, x, fitness, fraction):
    name = problem.lower()

    with open(ROOT / f"best_{name}_v13.json", "w") as f:
        json.dump({
            "problem": problem,
            "algorithm": "target_guided_beam_v13",
            "official_fitness": float(fitness),
            "cube_fraction": float(fraction),
            "chromosome": x.tolist()
        }, f, indent=2)

    submission = [{
        "decisionVector": x.tolist(),
        "problem": name,
        "challenge": CHALLENGE,
        "name": f"Target Guided Beam V13 - {problem}",
        "description": "Legal target-guided beam search"
    }]

    with open(ROOT / f"submission_{name}_v13.json", "w") as f:
        json.dump(submission, f, indent=2)


def replay_checked(initial, commands):
    cubes = ProgrammableCubes(initial.copy())

    for cube_id, move_id in commands:
        if cubes.apply_single_update_step(
            int(cube_id), int(move_id)
        ) != 1:
            raise RuntimeError("Illegal command in replay")

    return cubes


def optimize_v13(
    problem="ISS",
    beam_width=4,
    depth=8,
    cube_sample=40,
    seed=42
):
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

    source = ROOT / f"best_{problem.lower()}_v13.json"

    if not source.exists():
        source = ROOT / f"best_{problem.lower()}_v12.json"

    with open(source) as f:
        data = json.load(f)

    best_x = np.asarray(data["chromosome"], dtype=int)

    if not validate_chromosome(
        initial, best_x, num_cubes, max_commands
    ):
        raise RuntimeError("Starting solution is illegal")

    best_fitness = float(udp.fitness(best_x)[0])
    base_commands = best_x[:-1].reshape(-1, 2).tolist()

    base_cubes = replay_checked(initial, base_commands)

    base_fraction, base_distance = evaluate_positions(
        base_cubes.cube_position,
        types, targets, target_types
    )

    print("Starting fitness:", best_fitness, flush=True)
    print("Starting correct cubes:", f"{base_fraction:.2%}", flush=True)
    print("Starting distance:", base_distance, flush=True)
    print("Starting commands:", len(base_commands), flush=True)

    # Each beam item stores its sequence of added moves.
    beam = [(
        base_fraction - 0.0001 * base_distance,
        [],
        base_cubes.cube_position.copy()
    )]

    best_fraction = base_fraction

    for level in range(depth):
        candidates = []

        for _, extra_moves, positions in beam:
            cubes = ProgrammableCubes(positions.copy())

            sampled_cubes = rng.permutation(num_cubes)[
                :min(cube_sample, num_cubes)
            ]

            for cube_id in sampled_cubes:
                for move_id in range(6):
                    test = ProgrammableCubes(
                        cubes.cube_position.copy()
                    )

                    if test.apply_single_update_step(
                        int(cube_id), int(move_id)
                    ) != 1:
                        continue

                    new_moves = extra_moves + [
                        [int(cube_id), int(move_id)]
                    ]

                    if len(base_commands) + len(new_moves) > max_commands:
                        continue

                    fraction, distance = evaluate_positions(
                        test.cube_position,
                        types, targets, target_types
                    )

                    heuristic = fraction - 0.0001 * distance

                    candidates.append((
                        heuristic,
                        new_moves,
                        test.cube_position.copy(),
                        fraction,
                        distance
                    ))

        if not candidates:
            print("No legal candidates remain")
            break

        candidates.sort(key=lambda item: item[0], reverse=True)

        # Keep distinct states to preserve exploration diversity.
        next_beam = []
        seen = set()

        for item in candidates:
            positions_key = item[2].tobytes()

            if positions_key in seen:
                continue

            seen.add(positions_key)
            next_beam.append(item[:3])

            if len(next_beam) >= beam_width:
                break

        beam = next_beam

        # Evaluate the official fitness of promising candidates.
        for heuristic, extra_moves, positions in beam:
            all_commands = base_commands + extra_moves

            x = np.asarray(
                [v for pair in all_commands for v in pair] + [-1],
                dtype=int
            )

            if not validate_chromosome(
                initial, x, num_cubes, max_commands
            ):
                continue

            fitness = float(udp.fitness(x)[0])

            fraction, _ = evaluate_positions(
                positions,
                types, targets, target_types
            )

            if fitness < best_fitness - 1e-12:
                best_fitness = fitness
                best_x = x.copy()
                best_fraction = fraction

                save_result(
                    problem, best_x, best_fitness, best_fraction
                )

                print(
                    f"NEW BEST | level={level+1} | "
                    f"fitness={fitness:.10f} | "
                    f"correct={fraction:.2%} | "
                    f"commands={(len(x)-1)//2}",
                    flush=True
                )

        print(
            f"Level {level+1}/{depth} | "
            f"beam={len(beam)} | "
            f"best fitness={best_fitness:.10f}",
            flush=True
        )

    if not validate_chromosome(
        initial, best_x, num_cubes, max_commands
    ):
        raise RuntimeError("Final solution is illegal")

    verified = float(udp.fitness(best_x)[0])

    if not np.isclose(
        verified, best_fitness, rtol=0, atol=1e-10
    ):
        raise RuntimeError("Final fitness verification failed")

    save_result(problem, best_x, verified, best_fraction)

    print("\n========== V13 FINAL ==========")
    print("Scenario:", problem)
    print("Fitness:", verified)
    print("Correct cubes:", f"{best_fraction:.2%}")
    print("Commands:", (len(best_x)-1)//2)
    print("All moves legal:", True)


if __name__ == "__main__":
    problem = sys.argv[1] if len(sys.argv) > 1 else "ISS"
    beam_width = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    depth = int(sys.argv[3]) if len(sys.argv) > 3 else 8

    if problem not in SCENARIOS:
        raise ValueError("Unknown scenario")

    optimize_v13(problem, beam_width, depth)
