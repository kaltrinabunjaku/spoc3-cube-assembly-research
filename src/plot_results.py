
from pathlib import Path
import csv
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "figures"
OUTPUT.mkdir(exist_ok=True)

scenarios = ["iss", "jwst", "enterprise"]

for scenario in scenarios:
    file_path = ROOT / f"history_{scenario}.csv"

    evaluations = []
    best_fitness = []

    with open(file_path, newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            evaluations.append(int(row["evaluation"]))
            best_fitness.append(float(row["best_fitness"]))

    plt.figure(figsize=(10, 6))

    plt.plot(
        evaluations,
        best_fitness,
        linewidth=2,
        label="Best fitness"
    )

    plt.title(f"{scenario.upper()} - Optimization Progress")
    plt.xlabel("Number of Fitness Evaluations")
    plt.ylabel("Best Fitness")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_file = OUTPUT / f"{scenario}_optimization.png"
    plt.savefig(output_file, dpi=300)
    plt.close()

    print(f"Created: {output_file}")

print("\nAll optimization graphs generated successfully!")
