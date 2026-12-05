
import os
import sys
import json
import time
import numpy as np

from src.optimizer_v10 import (
    ROOT, ESA, SCENARIOS, CHALLENGE,
    ProgrammableCubes, programmable_cubes_UDP
)


def replay(initial, commands):
    cubes = ProgrammableCubes(initial.copy())

    for cube_id, move_id in commands:
        if cubes.apply_single_update_step(
            int(cube_id), int(move_id)
        ) != 1:
            return None

    return cubes


def correct_count(positions, types, targets, target_types):
    correct = 0
    for t in np.unique(types):
        target_set = set(
            map(tuple, targets[target_types == t])
        )
        correct += sum(
            tuple(p) in target_set
            for p in positions[types == t]
        )
    return correct


def save_best(problem, x, fitness, correct):
    name = problem.lower()

    with open(ROOT / f"best_{name}_v16.json", "w") as f:
        json.dump({
            "problem": problem,
            "algorithm": "target_segment_beam_v16",
            "official_fitness": float(fitness),
            "correct_cubes": int(correct),
            "chromosome": x.tolist()
        }, f, indent=2)

    with open(ROOT / f"submission_{name}_v16.json", "w") as f:
        json.dump([{
            "decisionVector": x.tolist(),
            "problem": name,
            "challenge": CHALLENGE,
            "name": f"Target Segment Beam V16 - {problem}",
            "description": "Legal target-guided segment optimization"
        }], f, indent=2)


def optimize(problem="ISS", attempts=30, seed=42):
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
        ROOT / f"best_{problem.lower()}_v16.json",
        ROOT / f"best_{problem.lower()}_v15.json",
        ROOT / f"best_{problem.lower()}_v13.json",
    ]

    best_x = None
    best_fitness = float("inf")

    for path in sources:
        if not path.exists():
            continue

        with open(path) as f:
            data = json.load(f)

        x = np.asarray(data["chromosome"], dtype=int)

        if (
            x.ndim != 1
            or len(x) % 2 != 1
            or x[-1] != -1
            or np.any(x[:-1] == -1)
            or (len(x)-1)//2 > max_commands
            or np.any(x[:-1:2] < 0)
            or np.any(x[:-1:2] >= num_cubes)
            or np.any(x[1:-1:2] < 0)
            or np.any(x[1:-1:2] >= 6)
        ):
            continue

        commands = x[:-1].reshape(-1, 2).tolist()
        cubes = replay(initial, commands)

        if cubes is None:
            continue

        fitness = float(udp.fitness(x)[0])

        if fitness < best_fitness:
            best_x = x.copy()
            best_fitness = fitness

    if best_x is None:
        raise RuntimeError("No valid starting solution")

    commands = best_x[:-1].reshape(-1, 2).tolist()
    cubes = replay(initial, commands)
    best_correct = correct_count(
        cubes.cube_position, types, targets, target_types
    )

    save_best(problem, best_x, best_fitness, best_correct)

    print("Starting fitness:", best_fitness, flush=True)
    print("Starting correct:", best_correct, "/", num_cubes, flush=True)
    print("Starting commands:", len(commands), flush=True)

    improvements = 0
    valid_candidates = 0
    start_time = time.time()

    for attempt in range(attempts):
        base = best_x[:-1].reshape(-1, 2).tolist()
        n = len(base)

        # Search near the end or inside the existing sequence.
        if rng.random() < 0.5:
            start = n
            end = n
        else:
            start = int(rng.integers(n))
            end = min(n, start + int(rng.integers(1, 5)))

        prefix = base[:start]
        suffix = base[end:]

        prefix_cubes = replay(initial, prefix)
        if prefix_cubes is None:
            raise RuntimeError("Invalid best prefix")

        # Beam stores (new segment, cube positions).
        beam = [([], prefix_cubes.cube_position.copy())]
        beam_width = 4
        depth = 3

        for level in range(depth):
            candidates = []
            seen = set()

            for segment, positions in beam:
                sampled = rng.permutation(num_cubes)[
                    :min(30, num_cubes)
                ]

                for cube_id in sampled:
                    for move_id in range(6):
                        test = ProgrammableCubes(
                            positions.copy()
                        )

                        if test.apply_single_update_step(
                            int(cube_id), int(move_id)
                        ) != 1:
                            continue

                        new_segment = segment + [
                            [int(cube_id), int(move_id)]
                        ]

                        candidate_commands = (
                            prefix + new_segment + suffix
                        )

                        if len(candidate_commands) > max_commands:
                            continue

                        # The suffix must remain legal too.
                        final_cubes = replay(
                            initial, candidate_commands
                        )

                        if final_cubes is None:
                            continue

                        key = final_cubes.cube_position.tobytes()
                        if key in seen:
                            continue
                        seen.add(key)

                        correct = correct_count(
                            final_cubes.cube_position,
                            types, targets, target_types
                        )

                        candidates.append((
                            correct,
                            new_segment,
                            test.cube_position.copy(),
                            final_cubes.cube_position.copy(),
                            candidate_commands
                        ))

            if not candidates:
                break

            candidates.sort(
                key=lambda item: item[0],
                reverse=True
            )

            selected = candidates[:beam_width]

            beam = [
                (segment, positions)
                for _, segment, positions, _, _ in selected
            ]

            for correct, segment, positions, final_pos, candidate_commands in selected:
                valid_candidates += 1

                x = np.asarray(
                    [
                        v for pair in candidate_commands
                        for v in pair
                    ] + [-1],
                    dtype=int
                )

                fitness = float(udp.fitness(x)[0])

                if fitness < best_fitness - 1e-12:
                    best_fitness = fitness
                    best_x = x.copy()
                    best_correct = correct
                    improvements += 1

                    save_best(
                        problem, best_x,
                        best_fitness, best_correct
                    )

                    print(
                        f"NEW BEST | attempt={attempt+1} | "
                        f"fitness={fitness:.10f} | "
                        f"correct={correct}/{num_cubes} | "
                        f"commands={len(candidate_commands)}",
                        flush=True
                    )

        print(
            f"Attempt {attempt+1}/{attempts} | "
            f"best={best_fitness:.10f} | "
            f"correct={best_correct}/{num_cubes}",
            flush=True
        )

    final_commands = best_x[:-1].reshape(-1, 2).tolist()
    final_cubes = replay(initial, final_commands)

    if final_cubes is None:
        raise RuntimeError("Final solution is illegal")

    verified = float(udp.fitness(best_x)[0])

    if not np.isclose(
        verified, best_fitness, rtol=0, atol=1e-10
    ):
        raise RuntimeError("Fitness mismatch")

    print("\n========== V16 FINAL ==========")
    print("Fitness:", verified)
    print("Correct cubes:", best_correct, "/", num_cubes)
    print("Commands:", len(final_commands))
    print("All moves legal:", True)
    print("Valid candidates:", valid_candidates)
    print("Improvements:", improvements)
    print("Time:", round(time.time()-start_time, 2), "seconds")


if __name__ == "__main__":
    problem = sys.argv[1] if len(sys.argv) > 1 else "ISS"
    attempts = int(sys.argv[2]) if len(sys.argv) > 2 else 30

    if problem not in SCENARIOS:
        raise ValueError("Unknown scenario")

    optimize(problem, attempts, seed=123)
