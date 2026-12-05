
import os
import sys
import json
import numpy as np

from src.optimizer_v10 import (
    ROOT, ESA, SCENARIOS, CHALLENGE,
    ProgrammableCubes, programmable_cubes_UDP,
    evaluate_positions
)


def replay_checked(initial, commands):
    cubes = ProgrammableCubes(initial.copy())

    for i, (cube_id, move_id) in enumerate(commands):
        result = cubes.apply_single_update_step(
            int(cube_id), int(move_id)
        )
        if result != 1:
            raise RuntimeError(
                f"Illegal move at command {i + 1}"
            )

    return cubes


def save_result(problem, x, fitness, fraction):
    name = problem.lower()

    data = {
        "problem": problem,
        "algorithm": "multistart_beam_v14",
        "official_fitness": float(fitness),
        "cube_fraction": float(fraction),
        "chromosome": x.tolist()
    }

    with open(ROOT / f"best_{name}_v14.json", "w") as f:
        json.dump(data, f, indent=2)

    submission = [{
        "decisionVector": x.tolist(),
        "problem": name,
        "challenge": CHALLENGE,
        "name": f"Multi-start Beam V14 - {problem}",
        "description": "Legal multi-start target-guided search"
    }]

    with open(
        ROOT / f"submission_{name}_v14.json", "w"
    ) as f:
        json.dump(submission, f, indent=2)


def optimize_v14(
    problem="ISS",
    restarts=10,
    depth=6,
    beam_width=5,
    cube_sample=35,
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

    source = ROOT / f"best_{problem.lower()}_v14.json"
    if not source.exists():
        source = ROOT / f"best_{problem.lower()}_v13.json"

    with open(source) as f:
        data = json.load(f)

    best_x = np.asarray(data["chromosome"], dtype=int)

    if (
        best_x.ndim != 1
        or len(best_x) % 2 != 1
        or best_x[-1] != -1
        or np.any(best_x[:-1] == -1)
        or (len(best_x) - 1) // 2 > max_commands
        or np.any(best_x[:-1:2] < 0)
        or np.any(best_x[:-1:2] >= num_cubes)
        or np.any(best_x[1:-1:2] < 0)
        or np.any(best_x[1:-1:2] >= 6)
    ):
        raise RuntimeError("Invalid starting chromosome")

    best_commands = best_x[:-1].reshape(-1, 2).tolist()
    best_cubes = replay_checked(initial, best_commands)

    best_fitness = float(udp.fitness(best_x)[0])
    best_fraction, _ = evaluate_positions(
        best_cubes.cube_position,
        types, targets, target_types
    )

    save_result(problem, best_x, best_fitness, best_fraction)

    print("Starting fitness:", best_fitness)
    print("Starting correct:", f"{best_fraction:.2%}")
    print("Starting commands:", len(best_commands))

    improvements = 0

    for restart in range(restarts):
        # Continue from the best solution discovered so far.
        base_commands = best_x[:-1].reshape(-1, 2).tolist()
        base_cubes = replay_checked(initial, base_commands)

        # Beam item: (extra moves, positions, heuristic)
        fraction, distance = evaluate_positions(
            base_cubes.cube_position,
            types, targets, target_types
        )

        beam = [(
            [],
            base_cubes.cube_position.copy(),
            fraction - 0.0001 * distance
        )]

        print(
            f"\nRestart {restart + 1}/{restarts}",
            flush=True
        )

        for level in range(depth):
            candidates = []
            seen = set()

            for extra, positions, _ in beam:
                cube_ids = rng.permutation(num_cubes)[
                    :min(cube_sample, num_cubes)
                ]

                for cube_id in cube_ids:
                    for move_id in rng.permutation(6):
                        test = ProgrammableCubes(
                            positions.copy()
                        )

                        if test.apply_single_update_step(
                            int(cube_id), int(move_id)
                        ) != 1:
                            continue

                        new_extra = extra + [
                            [int(cube_id), int(move_id)]
                        ]

                        if (
                            len(base_commands) + len(new_extra)
                            > max_commands
                        ):
                            continue

                        key = test.cube_position.tobytes()
                        if key in seen:
                            continue
                        seen.add(key)

                        fraction, distance = evaluate_positions(
                            test.cube_position,
                            types, targets, target_types
                        )

                        heuristic = (
                            fraction - 0.0001 * distance
                        )

                        candidates.append((
                            new_extra,
                            test.cube_position.copy(),
                            heuristic,
                            fraction
                        ))

            if not candidates:
                break

            candidates.sort(
                key=lambda item: item[2],
                reverse=True
            )

            # Preserve a little diversity among good candidates.
            pool = candidates[:min(
                len(candidates), beam_width * 4
            )]

            selected = pool[:min(beam_width, len(pool))]

            if len(pool) > beam_width and beam_width > 1:
                selected[-1] = pool[
                    int(rng.integers(beam_width, len(pool)))
                ]

            beam = [
                (extra, positions, heuristic)
                for extra, positions, heuristic, _ in selected
            ]

            for extra, positions, heuristic in beam:
                commands = base_commands + extra

                x = np.asarray(
                    [
                        value
                        for pair in commands
                        for value in pair
                    ] + [-1],
                    dtype=int
                )

                # Replay the entire sequence before acceptance.
                try:
                    replay_checked(initial, commands)
                except RuntimeError:
                    continue

                fitness = float(udp.fitness(x)[0])

                if fitness < best_fitness - 1e-12:
                    fraction, _ = evaluate_positions(
                        positions,
                        types, targets, target_types
                    )

                    best_fitness = fitness
                    best_x = x.copy()
                    best_fraction = fraction
                    improvements += 1

                    save_result(
                        problem, best_x,
                        best_fitness, best_fraction
                    )

                    print(
                        f"NEW BEST | restart={restart+1} | "
                        f"level={level+1} | "
                        f"fitness={fitness:.10f} | "
                        f"correct={fraction:.2%} | "
                        f"commands={(len(x)-1)//2}",
                        flush=True
                    )

        print(
            f"Completed restart {restart+1} | "
            f"best={best_fitness:.10f}",
            flush=True
        )

    final_commands = best_x[:-1].reshape(-1, 2).tolist()
    replay_checked(initial, final_commands)

    verified = float(udp.fitness(best_x)[0])

    if not np.isclose(
        verified, best_fitness, rtol=0, atol=1e-10
    ):
        raise RuntimeError("Fitness verification failed")

    print("\n========== V14 FINAL ==========")
    print("Scenario:", problem)
    print("Fitness:", verified)
    print("Correct cubes:", f"{best_fraction:.2%}")
    print("Commands:", len(final_commands))
    print("All moves legal:", True)
    print("Improvements:", improvements)


if __name__ == "__main__":
    problem = sys.argv[1] if len(sys.argv) > 1 else "ISS"
    restarts = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    depth = int(sys.argv[3]) if len(sys.argv) > 3 else 6

    if problem not in SCENARIOS:
        raise ValueError("Unknown scenario")

    optimize_v14(problem, restarts, depth)
