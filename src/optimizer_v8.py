
from pathlib import Path
import os
import sys
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ESA = ROOT / "esa_reference"
sys.path.insert(0, str(ESA))

from programmable_cubes_UDP import programmable_cubes_UDP

CHALLENGE = "spoc-3-programmable-cubes"

SCENARIOS = {
    "ISS": (148, 6000),
    "JWST": (643, 30000),
    "Enterprise": (1472, 100000),
}


def load_best(problem, udp):
    name = problem.lower()
    versions = ["v8", "v71", "v7", "v6", "v5", "v4", "v3", "v2", ""]

    candidates = []

    for version in versions:
        suffix = f"_{version}" if version else ""
        path = ROOT / f"best_{name}{suffix}.json"

        if not path.exists():
            continue

        with open(path) as f:
            data = json.load(f)

        if "chromosome" not in data:
            continue

        x = np.asarray(data["chromosome"], dtype=int)
        n, limit = SCENARIOS[problem]

        if len(x) % 2 != 1 or x[-1] != -1:
            continue

        if np.any(x[:-1] == -1):
            continue

        count = (len(x) - 1) // 2

        if count > limit:
            continue

        if np.any(x[:-1:2] < 0) or np.any(x[:-1:2] >= n):
            continue

        if np.any(x[1:-1:2] < 0) or np.any(x[1:-1:2] >= 6):
            continue

        fitness = float(udp.fitness(x)[0])
        candidates.append((fitness, x, path))

    if not candidates:
        raise FileNotFoundError("No previous solution found")

    return min(candidates, key=lambda item: item[0])


def mutate(x, rng, num_cubes, max_commands):
    commands = x[:-1].reshape(-1, 2).copy()
    count = len(commands)

    operation = int(rng.integers(0, 6))

    if operation == 0 and count:
        # Change cube ID
        i = int(rng.integers(count))
        commands[i, 0] = rng.integers(num_cubes)

    elif operation == 1 and count:
        # Change move ID
        i = int(rng.integers(count))
        commands[i, 1] = rng.integers(6)

    elif operation == 2 and count >= 2:
        # Swap two commands
        i, j = rng.choice(count, size=2, replace=False)
        commands[[i, j]] = commands[[j, i]]

    elif operation == 3 and count:
        # Remove a short block
        length = min(count, int(rng.choice([1, 2, 3, 5])))
        start = int(rng.integers(count - length + 1))
        commands = np.delete(
            commands,
            np.s_[start:start + length],
            axis=0
        )

    elif operation == 4 and count < max_commands:
        # Insert new random command
        index = int(rng.integers(count + 1))
        new_command = np.array([[
            rng.integers(num_cubes),
            rng.integers(6)
        ]], dtype=int)

        commands = np.concatenate([
            commands[:index],
            new_command,
            commands[index:]
        ])

    elif operation == 5 and count >= 2:
        # Move one command to another position
        i = int(rng.integers(count))
        j = int(rng.integers(count))
        command = commands[i].copy()
        commands = np.delete(commands, i, axis=0)
        commands = np.insert(commands, j, command, axis=0)

    return np.concatenate([
        commands.flatten(),
        np.array([-1], dtype=int)
    ])


def save_best(problem, x, fitness):
    name = problem.lower()

    data = {
        "problem": problem,
        "algorithm": "adaptive_sequence_optimization_v8",
        "official_fitness": fitness,
        "commands": (len(x) - 1) // 2,
        "chromosome": x.tolist()
    }

    output = ROOT / f"best_{name}_v8.json"
    temp = ROOT / f"best_{name}_v8.tmp"

    with open(temp, "w") as f:
        json.dump(data, f, indent=2)

    temp.replace(output)

    submission = [{
        "decisionVector": x.tolist(),
        "problem": name,
        "challenge": CHALLENGE,
        "name": f"Adaptive Sequence V8 - {problem}",
        "description": "Adaptive mutation and simulated annealing"
    }]

    with open(ROOT / f"submission_{name}_v8.json", "w") as f:
        json.dump(submission, f, indent=2)


def optimize(problem="ISS", iterations=5000, seed=42):
    rng = np.random.default_rng(seed)
    os.chdir(ESA)

    udp = programmable_cubes_UDP(problem)
    num_cubes, max_commands = SCENARIOS[problem]

    best_fitness, best_x, source = load_best(problem, udp)

    current_x = best_x.copy()
    current_fitness = best_fitness

    print("Loaded:", source)
    print("Starting fitness:", best_fitness)
    print("Starting commands:", (len(best_x) - 1) // 2)

    save_best(problem, best_x, best_fitness)

    for iteration in range(iterations):
        candidate = mutate(
            current_x, rng,
            num_cubes, max_commands
        )

        candidate_fitness = float(udp.fitness(candidate)[0])
        delta = candidate_fitness - current_fitness

        progress = iteration / max(iterations, 1)
        temperature = max(
            0.00001,
            0.005 * (1 - progress) ** 2
        )

        if delta <= 0 or rng.random() < math.exp(
            max(-700, -delta / temperature)
        ):
            current_x = candidate
            current_fitness = candidate_fitness

        if candidate_fitness < best_fitness - 1e-12:
            best_fitness = candidate_fitness
            best_x = candidate.copy()

            save_best(problem, best_x, best_fitness)

            print(
                f"NEW BEST | iteration={iteration+1} "
                f"| fitness={best_fitness:.9f} "
                f"| commands={(len(best_x)-1)//2}",
                flush=True
            )

        # Restart from global best periodically
        if (iteration + 1) % 1000 == 0:
            current_x = best_x.copy()
            current_fitness = best_fitness

        if (iteration + 1) % 500 == 0:
            print(
                f"{problem} | {iteration+1}/{iterations} "
                f"| best={best_fitness:.9f}",
                flush=True
            )

    print("\n========== FINAL ==========")
    print("Problem:", problem)
    print("Best official fitness:", best_fitness)
    print("Commands:", (len(best_x)-1)//2)
    print("===========================")


if __name__ == "__main__":
    problem = sys.argv[1] if len(sys.argv) > 1 else "ISS"
    iterations = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42

    if problem not in SCENARIOS:
        raise ValueError("Unknown scenario")

    optimize(problem, iterations, seed)
