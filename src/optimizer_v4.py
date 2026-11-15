
from pathlib import Path
import sys
import json
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "esa_reference"))

from programmable_cubes_UDP import programmable_cubes_UDP

SCENARIOS = {
    "ISS": 148,
    "JWST": 643,
    "Enterprise": 1472,
}

MAX_COMMANDS = {
    "ISS": 6000,
    "JWST": 30000,
    "Enterprise": 100000,
}


def evaluate(udp, chromosome):
    return -float(udp.fitness(chromosome)[0])


def load_best(problem):
    path = ROOT / f"best_{problem.lower()}_v3.json"

    with open(path) as f:
        data = json.load(f)

    return np.asarray(data["chromosome"], dtype=int)


def mutate(solution, rng, num_cubes, max_commands):
    commands = solution[:-1].reshape(-1, 2).copy()
    n = len(commands)

    operation = int(rng.integers(0, 5))

    if operation == 0 and n > 0:
        i = int(rng.integers(n))
        commands[i, 0] = rng.integers(num_cubes)

    elif operation == 1 and n > 0:
        i = int(rng.integers(n))
        commands[i, 1] = rng.integers(6)

    elif operation == 2 and n > 1:
        i, j = rng.choice(n, size=2, replace=False)
        commands[[i, j]] = commands[[j, i]]

    elif operation == 3 and n < max_commands:
        i = int(rng.integers(n + 1))
        new_command = np.array([[
            rng.integers(num_cubes),
            rng.integers(6)
        ]])
        commands = np.insert(commands, i, new_command, axis=0)

    elif operation == 4 and n > 1:
        i = int(rng.integers(n))
        commands = np.delete(commands, i, axis=0)

    return np.concatenate(
        [commands.flatten(), np.array([-1])]
    ).astype(int)


import os
def optimize(problem, iterations=5000, seed=42):
    rng = np.random.default_rng(seed)

    os.chdir(ROOT / "esa_reference")

    udp = programmable_cubes_UDP(problem)

    num_cubes = SCENARIOS[problem]
    max_commands = MAX_COMMANDS[problem]

    current = load_best(problem)
    current_score = evaluate(udp, current)

    best = current.copy()
    best_score = current_score

    print(f"Starting {problem}")
    print(f"V3 score: {best_score:.6f}", flush=True)

    evaluations = 1
    stagnation = 0

    for iteration in range(iterations):
        candidate = mutate(
            current, rng, num_cubes, max_commands
        )

        candidate_score = evaluate(udp, candidate)
        evaluations += 1

        if candidate_score >= current_score:
            current = candidate
            current_score = candidate_score

        if candidate_score > best_score:
            best = candidate.copy()
            best_score = candidate_score
            stagnation = 0

            print(
                f"Iteration {iteration + 1}: "
                f"New best = {best_score:.6f}",
                flush=True
            )
        else:
            stagnation += 1

        if stagnation >= 500:
            current = best.copy()
            current_score = best_score
            stagnation = 0

        if (iteration + 1) % 500 == 0:
            print(
                f"{problem}: {iteration + 1}/{iterations} "
                f"| Best: {best_score:.6f}",
                flush=True
            )

    output = ROOT / f"best_{problem.lower()}_v4.json"

    with open(output, "w") as f:
        json.dump({
            "problem": problem,
            "algorithm": "adaptive_local_search_v4",
            "score": best_score,
            "official_fitness": -best_score,
            "evaluations": evaluations,
            "chromosome": best.tolist()
        }, f, indent=2)

    print(f"\nFinished {problem}")
    print(f"Best score: {best_score:.6f}")
    print(f"Official fitness: {-best_score:.6f}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    problem = sys.argv[1] if len(sys.argv) > 1 else "ISS"

    if problem not in SCENARIOS:
        raise ValueError("Unknown scenario")

    optimize(problem)
