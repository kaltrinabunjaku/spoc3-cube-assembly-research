
from pathlib import Path
import os
import sys
import json
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ESA = ROOT / "esa_reference"
sys.path.insert(0, str(ESA))

from programmable_cubes_UDP import programmable_cubes_UDP

CHALLENGE = "spoc-3-programmable-cubes"

LIMITS = {
    "ISS": (148, 6000),
    "JWST": (643, 30000),
    "Enterprise": (1472, 100000),
}


def load_best(problem, udp):
    name = problem.lower()
    candidates = []

    for version in ["v71", "v7", "v6", "v5", "v4", "v3", "v2", ""]:
        suffix = f"_{version}" if version else ""
        path = ROOT / f"best_{name}{suffix}.json"

        if not path.exists():
            continue

        with open(path) as f:
            data = json.load(f)

        if "chromosome" not in data:
            continue

        x = np.asarray(data["chromosome"], dtype=int)

        if len(x) % 2 != 1 or x[-1] != -1:
            continue

        if np.any(x[:-1] == -1):
            continue

        n, limit = LIMITS[problem]
        if (len(x) - 1) // 2 > limit:
            continue

        if np.any(x[:-1:2] < 0) or np.any(x[:-1:2] >= n):
            continue

        if np.any(x[1:-1:2] < 0) or np.any(x[1:-1:2] >= 6):
            continue

        fitness = float(udp.fitness(x)[0])
        candidates.append((fitness, x, str(path)))

    if not candidates:
        raise FileNotFoundError("No valid previous solution found")

    return min(candidates, key=lambda item: item[0])


def save_best(problem, x, fitness):
    name = problem.lower()

    result = {
        "problem": problem,
        "algorithm": "warm_start_command_pruning_v71",
        "official_fitness": fitness,
        "commands": (len(x) - 1) // 2,
        "chromosome": x.tolist()
    }

    output = ROOT / f"best_{name}_v71.json"
    temporary = ROOT / f"best_{name}_v71.tmp"

    with open(temporary, "w") as f:
        json.dump(result, f, indent=2)

    temporary.replace(output)

    submission = [{
        "decisionVector": x.tolist(),
        "problem": name,
        "challenge": CHALLENGE,
        "name": f"Command Pruning V71 - {problem}",
        "description": "Warm-start optimization verified by ESA fitness"
    }]

    submission_path = ROOT / f"submission_{name}_v71.json"
    with open(submission_path, "w") as f:
        json.dump(submission, f, indent=2)


def optimize(problem="ISS", iterations=1000, seed=42):
    rng = np.random.default_rng(seed)
    os.chdir(ESA)

    udp = programmable_cubes_UDP(problem)

    best_fitness, best_x, source = load_best(problem, udp)

    print("Loaded:", source)
    print("Starting fitness:", best_fitness)
    print("Starting commands:", (len(best_x) - 1) // 2)

    save_best(problem, best_x, best_fitness)

    for iteration in range(iterations):
        commands = best_x[:-1].reshape(-1, 2)
        count = len(commands)

        if count == 0:
            break

        # Remove a random consecutive block of commands.
        block_size = int(rng.choice([1, 2, 3, 5, 10, 20]))
        block_size = min(block_size, count)

        start = int(rng.integers(0, count - block_size + 1))

        candidate_commands = np.concatenate([
            commands[:start],
            commands[start + block_size:]
        ])

        candidate = np.concatenate([
            candidate_commands.flatten(),
            np.array([-1], dtype=int)
        ])

        fitness = float(udp.fitness(candidate)[0])

        if fitness < best_fitness - 1e-12:
            best_fitness = fitness
            best_x = candidate.copy()

            save_best(problem, best_x, best_fitness)

            print(
                f"NEW BEST | iteration={iteration+1} "
                f"| fitness={fitness:.9f} "
                f"| commands={(len(best_x)-1)//2}",
                flush=True
            )

        if (iteration + 1) % 100 == 0:
            print(
                f"{problem} | {iteration+1}/{iterations} "
                f"| best={best_fitness:.9f}",
                flush=True
            )

    final_fitness = float(udp.fitness(best_x)[0])

    print("\n========== FINAL ==========")
    print("Problem:", problem)
    print("Official fitness:", final_fitness)
    print("Commands:", (len(best_x)-1)//2)
    print("Saved: best_" + problem.lower() + "_v71.json")
    print("===========================")


if __name__ == "__main__":
    problem = sys.argv[1] if len(sys.argv) > 1 else "ISS"
    iterations = int(sys.argv[2]) if len(sys.argv) > 2 else 1000

    if problem not in LIMITS:
        raise ValueError("Unknown scenario")

    optimize(problem, iterations)
