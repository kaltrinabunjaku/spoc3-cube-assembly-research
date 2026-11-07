
from pathlib import Path
import sys
import json
import csv
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ESA_PATH = PROJECT_ROOT / "esa_reference"
sys.path.insert(0, str(ESA_PATH))

from programmable_cubes_UDP import programmable_cubes_UDP

SCENARIOS = {
    "ISS": {"cubes": 148, "max_cmds": 6000},
    "JWST": {"cubes": 643, "max_cmds": 30000},
    "Enterprise": {"cubes": 1472, "max_cmds": 100000},
}


def generate_solution(rng, num_cubes, num_commands):
    commands = np.column_stack((
        rng.integers(0, num_cubes, size=num_commands),
        rng.integers(0, 6, size=num_commands)
    )).flatten()

    return np.append(commands, -1).astype(int)


def mutate_solution(solution, rng, num_cubes, mutation_rate):
    candidate = solution.copy()
    num_commands = (len(candidate) - 1) // 2

    changes = max(1, int(num_commands * mutation_rate))

    for _ in range(changes):
        index = int(rng.integers(0, num_commands))
        position = index * 2

        if rng.random() < 0.5:
            candidate[position] = int(
                rng.integers(0, num_cubes)
            )
        else:
            candidate[position + 1] = int(
                rng.integers(0, 6)
            )

    return candidate


def evaluate(udp, solution):
    return float(udp.fitness(solution)[0])


def optimize(
    problem,
    iterations=300,
    restarts=5,
    num_commands=100,
    seed=42
):
    config = SCENARIOS[problem]
    num_cubes = config["cubes"]
    num_commands = min(num_commands, config["max_cmds"])

    rng = np.random.default_rng(seed)
    udp = programmable_cubes_UDP(problem)

    best_solution = None
    best_fitness = float("-inf")
    history = []
    evaluations = 0

    for restart in range(restarts):
        current = generate_solution(
            rng, num_cubes, num_commands
        )

        current_fitness = evaluate(udp, current)
        evaluations += 1
        stagnation = 0

        if current_fitness > best_fitness:
            best_solution = current.copy()
            best_fitness = current_fitness

        print(
            f"{problem} | Restart {restart + 1} | "
            f"Initial fitness: {current_fitness:.6f}",
            flush=True
        )

        for iteration in range(1, iterations + 1):

            if stagnation < 20:
                mutation_rate = 0.01
            elif stagnation < 50:
                mutation_rate = 0.05
            else:
                mutation_rate = 0.15

            candidate = mutate_solution(
                current,
                rng,
                num_cubes,
                mutation_rate
            )

            candidate_fitness = evaluate(udp, candidate)
            evaluations += 1

            if candidate_fitness > current_fitness:
                current = candidate
                current_fitness = candidate_fitness
                stagnation = 0
            else:
                stagnation += 1

            if current_fitness > best_fitness:
                best_solution = current.copy()
                best_fitness = current_fitness

                print(
                    f"New best | {problem} | "
                    f"Fitness: {best_fitness:.6f}",
                    flush=True
                )

            history.append({
                "evaluation": evaluations,
                "restart": restart + 1,
                "iteration": iteration,
                "current_fitness": current_fitness,
                "best_fitness": best_fitness,
                "mutation_rate": mutation_rate
            })

    output_path = PROJECT_ROOT / (
        f"best_{problem.lower()}.json"
    )

    with open(output_path, "w") as file:
        json.dump({
            "problem": problem,
            "fitness": best_fitness,
            "chromosome": best_solution.tolist()
        }, file, indent=2)

    history_path = PROJECT_ROOT / (
        f"history_{problem.lower()}.csv"
    )

    with open(history_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "evaluation",
                "restart",
                "iteration",
                "current_fitness",
                "best_fitness",
                "mutation_rate"
            ]
        )
        writer.writeheader()
        writer.writerows(history)

    print(f"\nFinal fitness ({problem}): {best_fitness:.6f}")
    print(f"Saved solution: {output_path}")
    print(f"Saved history: {history_path}")

    return best_solution, best_fitness


if __name__ == "__main__":
    problem = sys.argv[1] if len(sys.argv) > 1 else "ISS"

    if problem not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {problem}")

    optimize(
        problem=problem,
        iterations=300,
        restarts=5,
        num_commands=100
    )
