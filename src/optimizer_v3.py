
from pathlib import Path
import sys
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "esa_reference"))

from programmable_cubes_UDP import programmable_cubes_UDP

SCENARIOS = {
    "ISS": 148,
    "JWST": 643,
    "Enterprise": 1472
}


def random_solution(rng, num_cubes, commands=100):
    chromosome = np.empty(2 * commands + 1, dtype=int)

    chromosome[:-1:2] = rng.integers(
        0, num_cubes, commands
    )
    chromosome[1:-1:2] = rng.integers(
        0, 6, commands
    )
    chromosome[-1] = -1

    return chromosome


def mutate(solution, rng, num_cubes, rate):
    candidate = solution.copy()
    n = (len(candidate) - 1) // 2
    changes = max(1, int(n * rate))

    for _ in range(changes):
        i = int(rng.integers(0, n)) * 2
        operation = int(rng.integers(0, 3))

        if operation == 0:
            candidate[i] = rng.integers(0, num_cubes)

        elif operation == 1:
            candidate[i + 1] = rng.integers(0, 6)

        else:
            j = int(rng.integers(0, n)) * 2

            temp = candidate[i:i + 2].copy()
            candidate[i:i + 2] = candidate[j:j + 2]
            candidate[j:j + 2] = temp

    return candidate


def evaluate(udp, chromosome):
    # ESA returns negative score.
    # Maximize positive score = minimize official fitness.
    return -float(udp.fitness(chromosome)[0])


def optimize(
    problem,
    iterations=2000,
    restarts=5,
    commands=100,
    seed=42
):
    rng = np.random.default_rng(seed)
    udp = programmable_cubes_UDP(problem)

    num_cubes = SCENARIOS[problem]

    best = None
    best_score = float("-inf")
    evaluations = 0

    for restart in range(restarts):
        current = random_solution(
            rng, num_cubes, commands
        )

        current_score = evaluate(udp, current)
        evaluations += 1

        if current_score > best_score:
            best = current.copy()
            best_score = current_score

        temperature = 0.01
        stagnation = 0

        print(
            f"{problem} | Restart {restart + 1}/{restarts}",
            flush=True
        )

        for iteration in range(iterations):
            rate = 0.02 if stagnation < 150 else 0.20

            candidate = mutate(
                current, rng, num_cubes, rate
            )

            candidate_score = evaluate(udp, candidate)
            evaluations += 1

            delta = candidate_score - current_score

            if delta >= 0 or rng.random() < math.exp(
                max(-700, delta / max(temperature, 1e-10))
            ):
                current = candidate
                current_score = candidate_score

            if candidate_score > best_score:
                best = candidate.copy()
                best_score = candidate_score
                stagnation = 0

                print(
                    f"New best score | {problem}: "
                    f"{best_score:.6f}",
                    flush=True
                )
            else:
                stagnation += 1

            temperature = max(
                0.00001,
                0.01 * (1 - iteration / iterations) ** 2
            )

    official_fitness = -best_score

    output = ROOT / f"best_{problem.lower()}_v3.json"

    with open(output, "w") as file:
        json.dump({
            "problem": problem,
            "algorithm": "simulated_annealing_with_swap",
            "score": best_score,
            "official_fitness": official_fitness,
            "evaluations": evaluations,
            "chromosome": best.tolist()
        }, file, indent=2)

    print("\n========== RESULTS ==========")
    print(f"Scenario: {problem}")
    print(f"Best score: {best_score:.6f}")
    print(f"Official ESA fitness: {official_fitness:.6f}")
    print(f"Evaluations: {evaluations}")
    print(f"Saved: {output}")
    print("=============================")


if __name__ == "__main__":
    problem = sys.argv[1] if len(sys.argv) > 1 else "ISS"

    if problem not in SCENARIOS:
        raise ValueError("Unknown scenario")

    optimize(problem)
