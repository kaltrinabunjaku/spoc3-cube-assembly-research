
from pathlib import Path
import sys
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "esa_reference"))

from programmable_cubes_UDP import programmable_cubes_UDP

SCENARIOS = {
    "ISS": {"cubes": 148, "max_cmds": 6000},
    "JWST": {"cubes": 643, "max_cmds": 30000},
    "Enterprise": {"cubes": 1472, "max_cmds": 100000},
}


def generate_solution(rng, num_cubes, num_commands):
    chromosome = np.empty(2 * num_commands + 1, dtype=int)
    chromosome[0:-1:2] = rng.integers(
        0, num_cubes, size=num_commands
    )
    chromosome[1:-1:2] = rng.integers(
        0, 6, size=num_commands
    )
    chromosome[-1] = -1
    return chromosome


def mutate(solution, rng, num_cubes, mutation_rate):
    candidate = solution.copy()
    n = (len(candidate) - 1) // 2

    changes = max(1, int(n * mutation_rate))

    for _ in range(changes):
        index = int(rng.integers(0, n)) * 2

        if rng.random() < 0.5:
            candidate[index] = int(
                rng.integers(0, num_cubes)
            )
        else:
            candidate[index + 1] = int(
                rng.integers(0, 6)
            )

    return candidate


def evaluate(udp, chromosome):
    return float(udp.fitness(chromosome)[0])


def optimize(problem, iterations=1000, restarts=5,
             num_commands=100, seed=42):

    config = SCENARIOS[problem]
    rng = np.random.default_rng(seed)
    udp = programmable_cubes_UDP(problem)

    num_commands = min(
        num_commands, config["max_cmds"]
    )

    best_solution = None
    best_fitness = float("-inf")
    evaluations = 0

    for restart in range(restarts):
        current = generate_solution(
            rng, config["cubes"], num_commands
        )
        current_fitness = evaluate(udp, current)
        evaluations += 1

        if current_fitness > best_fitness:
            best_solution = current.copy()
            best_fitness = current_fitness

        temperature = 0.01
        stagnation = 0

        print(
            f"{problem} | Restart {restart + 1}/{restarts} "
            f"| Initial: {current_fitness:.6f}",
            flush=True
        )

        for iteration in range(iterations):
            progress = iteration / max(1, iterations - 1)

            mutation_rate = (
                0.02 if stagnation < 100 else 0.15
            )

            candidate = mutate(
                current,
                rng,
                config["cubes"],
                mutation_rate
            )

            candidate_fitness = evaluate(udp, candidate)
            evaluations += 1

            delta = candidate_fitness - current_fitness

            if delta >= 0 or rng.random() < math.exp(
                max(-700, delta / max(temperature, 1e-10))
            ):
                current = candidate
                current_fitness = candidate_fitness

            if candidate_fitness > best_fitness:
                best_fitness = candidate_fitness
                best_solution = candidate.copy()
                stagnation = 0

                print(
                    f"New best | {problem} "
                    f"| Fitness: {best_fitness:.6f}",
                    flush=True
                )
            else:
                stagnation += 1

            temperature = max(
                0.00001,
                0.01 * (1 - progress) ** 2
            )

    output_path = ROOT / f"best_{problem.lower()}_v2.json"

    with open(output_path, "w") as file:
        json.dump({
            "problem": problem,
            "algorithm": "adaptive_simulated_annealing",
            "fitness": best_fitness,
            "evaluations": evaluations,
            "chromosome": best_solution.tolist()
        }, file, indent=2)

    print(f"\nFinal fitness ({problem}): {best_fitness:.6f}")
    print(f"Evaluations: {evaluations}")
    print(f"Saved: {output_path}")

    return best_solution, best_fitness


if __name__ == "__main__":
    problem = sys.argv[1] if len(sys.argv) > 1 else "ISS"

    if problem not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {problem}")

    optimize(problem)
