
from pathlib import Path
import os
import sys
import json
import time
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ESA = ROOT / "esa_reference"
sys.path.insert(0, str(ESA))

from programmable_cubes_UDP import programmable_cubes_UDP

SCENARIOS = {
    "ISS": (148, 6000, "iss"),
    "JWST": (643, 30000, "jwst"),
    "Enterprise": (1472, 100000, "enterprise"),
}

CHALLENGE = "spoc-3-programmable-cubes"


def validate(x, cubes, limit):
    x = np.asarray(x, dtype=np.int64)

    ends = np.where(x[::2] == -1)[0]
    if len(ends) == 0:
        raise ValueError("Missing terminator")

    n = int(ends[0])
    x = np.concatenate((x[:2*n], [-1]))

    if n > limit:
        raise ValueError("Too many commands")

    pairs = x[:-1].reshape(-1, 2)

    if np.any(pairs[:, 0] < 0) or np.any(pairs[:, 0] >= cubes):
        raise ValueError("Invalid cube ID")

    if np.any(pairs[:, 1] < 0) or np.any(pairs[:, 1] >= 6):
        raise ValueError("Invalid move ID")

    return x


def load_previous(problem, cubes, limit):
    candidates = []

    for version in ("v5", "v4", "v3", "v2", ""):
        suffix = f"_{version}" if version else ""
        path = ROOT / f"best_{problem.lower()}{suffix}.json"

        if not path.exists():
            continue

        try:
            with open(path) as f:
                data = json.load(f)

            x = validate(data["chromosome"], cubes, limit)
            candidates.append(x)

        except (KeyError, ValueError, TypeError) as e:
            print(f"Skipping {path.name}: {e}")

    return candidates


def random_solution(rng, cubes, length):
    pairs = np.column_stack((
        rng.integers(cubes, size=length),
        rng.integers(6, size=length)
    ))
    return np.append(pairs.flatten(), -1)


def mutate(parent, rng, cubes, limit, strength=1):
    pairs = parent[:-1].reshape(-1, 2).copy()

    for _ in range(strength):
        n = len(pairs)
        op = int(rng.integers(7))

        if op == 0 and n:
            i = int(rng.integers(n))
            pairs[i, 0] = rng.integers(cubes)

        elif op == 1 and n:
            i = int(rng.integers(n))
            pairs[i, 1] = rng.integers(6)

        elif op == 2 and n > 1:
            i, j = rng.choice(n, 2, replace=False)
            pairs[[i, j]] = pairs[[j, i]]

        elif op == 3 and n < limit:
            i = int(rng.integers(n + 1))
            new = np.array([[
                rng.integers(cubes),
                rng.integers(6)
            ]])
            pairs = np.insert(pairs, i, new, axis=0)

        elif op == 4 and n > 1:
            i = int(rng.integers(n))
            pairs = np.delete(pairs, i, axis=0)

        elif op == 5 and n > 2:
            length = min(n, int(rng.integers(2, 9)))
            i = int(rng.integers(n - length + 1))
            pairs[i:i+length] = np.column_stack((
                rng.integers(cubes, size=length),
                rng.integers(6, size=length)
            ))

        elif op == 6 and n > 3:
            length = min(n, int(rng.integers(2, 9)))
            i = int(rng.integers(n - length + 1))
            segment = pairs[i:i+length].copy()
            pairs = np.delete(
                pairs, np.s_[i:i+length], axis=0
            )
            j = int(rng.integers(len(pairs) + 1))
            pairs = np.insert(pairs, j, segment, axis=0)

    return np.append(pairs.flatten(), -1).astype(np.int64)


def evaluate(udp, x):
    return float(udp.fitness(x)[0])


def save_best(problem, x, fitness, evaluations):
    path = ROOT / f"best_{problem.lower()}_v5.json"

    data = {
        "problem": problem,
        "algorithm": "adaptive_evolutionary_search_v5",
        "score": -fitness,
        "official_fitness": fitness,
        "evaluations": evaluations,
        "chromosome": x.tolist()
    }

    temp = path.with_suffix(".tmp")
    with open(temp, "w") as f:
        json.dump(data, f, indent=2)
    temp.replace(path)

    return path


def create_submission(problem, x):
    cubes, limit, problem_id = SCENARIOS[problem]
    x = validate(x, cubes, limit)

    data = [{
        "decisionVector": x.tolist(),
        "problem": problem_id,
        "challenge": CHALLENGE,
        "name": f"Adaptive Search V5 - {problem}",
        "description": "Adaptive evolutionary optimization"
    }]

    path = ROOT / f"submission_{problem_id}.json"

    with open(path, "w") as f:
        json.dump(data, f, indent=2)

    return path


def optimize(problem, iterations=10000, seed=42):
    cubes, limit, _ = SCENARIOS[problem]

    rng = np.random.default_rng(seed)

    # ESA expects paths relative to its own directory.
    os.chdir(ESA)
    udp = programmable_cubes_UDP(problem)

    previous = load_previous(problem, cubes, limit)

    if not previous:
        previous = [random_solution(rng, cubes, 100)]

    evaluations = 0
    population = []

    for x in previous:
        score = evaluate(udp, x)
        evaluations += 1
        population.append((score, x.copy()))

    population.sort(key=lambda item: item[0])

    best_fitness, best = population[0]
    best = best.copy()

    print(f"\n===== {problem} =====", flush=True)
    print(f"Starting fitness: {best_fitness:.8f}", flush=True)
    print(f"Commands: {(len(best)-1)//2}", flush=True)

    save_best(problem, best, best_fitness, evaluations)
    create_submission(problem, best)

    # Keep several strong candidates for exploration.
    population = population[:8]
    stagnation = 0
    start = time.time()

    for iteration in range(1, iterations + 1):

        # Explore around the best solutions, occasionally
        # restarting from a random sequence.
        if rng.random() < 0.04:
            length = int(rng.integers(20, 201))
            candidate = random_solution(rng, cubes, length)
        else:
            index = int(rng.integers(len(population)))
            parent = population[index][1]

            if stagnation < 300:
                strength = int(rng.choice([1, 1, 2, 3]))
            elif stagnation < 1000:
                strength = int(rng.choice([2, 4, 8, 12]))
            else:
                strength = int(rng.choice([5, 10, 20, 40]))

            candidate = mutate(
                parent, rng, cubes, limit, strength
            )

        candidate = validate(candidate, cubes, limit)
        fitness = evaluate(udp, candidate)
        evaluations += 1

        if fitness < best_fitness - 1e-12:
            best_fitness = fitness
            best = candidate.copy()
            stagnation = 0

            save_best(
                problem, best, best_fitness, evaluations
            )
            create_submission(problem, best)

            print(
                f"NEW BEST | iteration={iteration} "
                f"| fitness={best_fitness:.8f} "
                f"| commands={(len(best)-1)//2}",
                flush=True
            )
        else:
            stagnation += 1

        # Maintain a small, diverse population.
        if fitness <= population[-1][0] or len(population) < 8:
            if not any(np.array_equal(candidate, p[1])
                       for p in population):
                population.append((fitness, candidate.copy()))
                population.sort(key=lambda item: item[0])
                population = population[:8]

        # Return search focus to the global best.
        if stagnation >= 1500:
            population = [(best_fitness, best.copy())]
            stagnation = 0

        if iteration % 500 == 0:
            elapsed = time.time() - start
            print(
                f"{problem} | {iteration}/{iterations} "
                f"| fitness={best_fitness:.8f} "
                f"| elapsed={elapsed:.1f}s",
                flush=True
            )

    # Verify the saved solution with the official simulator.
    verified = evaluate(udp, best)

    if not np.isclose(verified, best_fitness, atol=1e-9):
        raise RuntimeError("Final fitness verification failed")

    save_best(problem, best, verified, evaluations)
    submission = create_submission(problem, best)

    print("\n========== FINAL ==========")
    print("Problem:", problem)
    print("Official fitness:", verified)
    print("Commands:", (len(best)-1)//2)
    print("Evaluations:", evaluations)
    print("Submission:", submission)
    print("===========================")


if __name__ == "__main__":
    problem = sys.argv[1] if len(sys.argv) > 1 else "ISS"
    iterations = int(sys.argv[2]) if len(sys.argv) > 2 else 10000

    if problem not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {problem}")

    optimize(problem, iterations)
