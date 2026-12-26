import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import f1_score

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_FILE = "experiments/distribution_shift_predictions_16.csv"

OUTPUT_FILE = "experiments/ensemble_weight_stability_29.csv"
REPORT_FILE = "experiments/ensemble_weight_stability_29.txt"

BOOTSTRAP_ITERATIONS = 1000
RANDOM_SEED = 42

THRESHOLD = 0.50
WEIGHTS = np.round(np.arange(0.0, 1.01, 0.05), 2)

# --------------------------------------------------
# LOAD DEVELOPMENT DATA
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

df = df[df["dataset"] == "Development"].copy()

eff = df[df["model"] == "EfficientNet"].reset_index(drop=True)
vit = df[df["model"] == "ViT-Tiny"].reset_index(drop=True)

# Verify alignment.

if not np.array_equal(
    eff["actual_label"].to_numpy(),
    vit["actual_label"].to_numpy()
):
    raise ValueError("Label alignment failed.")

if not np.array_equal(
    eff["generator"].to_numpy(),
    vit["generator"].to_numpy()
):
    raise ValueError("Generator alignment failed.")

labels = eff["actual_label"].to_numpy()
generators = eff["generator"].to_numpy()

eff_probs = eff["ai_probability"].to_numpy()
vit_probs = vit["ai_probability"].to_numpy()

print("Development images:", len(labels))
print("Generators:", len(np.unique(generators)))

# --------------------------------------------------
# GENERATOR GROUPS
# --------------------------------------------------

generator_indices = {
    generator: np.where(generators == generator)[0]
    for generator in np.unique(generators)
}

rng = np.random.default_rng(RANDOM_SEED)

selected_weights = []

# --------------------------------------------------
# BOOTSTRAP ANALYSIS
# --------------------------------------------------

print("\nStarting bootstrap analysis...")

for iteration in range(BOOTSTRAP_ITERATIONS):

    sampled_indices = []

    # Resample independently within each generator.

    for generator, indices in generator_indices.items():

        sampled = rng.choice(
            indices,
            size=len(indices),
            replace=True
        )

        sampled_indices.extend(sampled)

    sampled_indices = np.asarray(sampled_indices)

    sampled_labels = labels[sampled_indices]

    sampled_eff = eff_probs[sampled_indices]
    sampled_vit = vit_probs[sampled_indices]

    weight_scores = []

    # Evaluate all 21 weight combinations.

    for weight in WEIGHTS:

        ensemble_probs = (
            weight * sampled_eff
            + (1.0 - weight) * sampled_vit
        )

        predictions = (
            ensemble_probs >= THRESHOLD
        ).astype(int)

        score = f1_score(
            sampled_labels,
            predictions,
            zero_division=0
        )

        weight_scores.append(score)

    weight_scores = np.asarray(weight_scores)

    # Find maximum F1.

    best_score = np.max(weight_scores)

    tied_indices = np.where(
        np.isclose(weight_scores, best_score)
    )[0]

    # Resolve ties by choosing the weight closest to 0.50.

    best_index = min(
        tied_indices,
        key=lambda index: abs(WEIGHTS[index] - 0.50)
    )

    best_weight = WEIGHTS[best_index]

    selected_weights.append({
        "Iteration": iteration + 1,
        "EfficientNet Weight": best_weight,
        "ViT Weight": 1.0 - best_weight,
        "Best F1": best_score
    })

    if (iteration + 1) % 100 == 0:
        print(
            f"Progress: {iteration + 1}/"
            f"{BOOTSTRAP_ITERATIONS}"
        )

# --------------------------------------------------
# RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(selected_weights)

weight_frequency = (
    results_df["EfficientNet Weight"]
    .value_counts()
    .sort_index()
    .reset_index()
)

weight_frequency.columns = [
    "EfficientNet Weight",
    "Frequency"
]

weight_frequency["Percentage"] = (
    weight_frequency["Frequency"]
    / BOOTSTRAP_ITERATIONS
    * 100
)

selected = results_df["EfficientNet Weight"]

median_weight = selected.median()
mean_weight = selected.mean()

q1 = selected.quantile(0.25)
q3 = selected.quantile(0.75)

std_weight = selected.std()

equal_frequency = (
    selected == 0.50
).sum()

optimized_frequency = (
    selected == 0.45
).sum()

# --------------------------------------------------
# REPORT
# --------------------------------------------------

report = [
    "VERITAS EXPERIMENT 29",
    "ENSEMBLE WEIGHT STABILITY ANALYSIS",
    "=" * 75,
    "",
    "CONFIGURATION",
    "-" * 75,
    f"Bootstrap iterations: {BOOTSTRAP_ITERATIONS}",
    f"Threshold: {THRESHOLD}",
    f"Weight combinations: {len(WEIGHTS)}",
    "Sampling: Generator-stratified",
    "",
    "WEIGHT DISTRIBUTION",
    "-" * 75,
    f"Mean EfficientNet weight: {mean_weight:.4f}",
    f"Median EfficientNet weight: {median_weight:.4f}",
    f"Standard deviation: {std_weight:.4f}",
    f"25th percentile: {q1:.4f}",
    f"75th percentile: {q3:.4f}",
    f"Interquartile range: {q3 - q1:.4f}",
    "",
    "SELECTION FREQUENCY",
    "-" * 75,
    f"Equal weight (0.50): {equal_frequency}",
    f"Previously selected weight (0.45): {optimized_frequency}",
    "",
    "COMPLETE WEIGHT FREQUENCY TABLE",
    "-" * 75,
    weight_frequency.round(3).to_string(index=False),
    "",
    "INTERPRETATION",
    "-" * 75
]

if std_weight <= 0.05:
    report.append(
        "Selected ensemble weights show relatively low variability."
    )
elif std_weight <= 0.10:
    report.append(
        "Selected ensemble weights show moderate variability."
    )
else:
    report.append(
        "Selected ensemble weights show substantial variability."
    )

report.extend([
    "",
    "IMPORTANT LIMITATIONS:",
    "This analysis measures weight-selection stability within",
    "the Development dataset and its generator composition.",
    "It does not establish generalization to unseen generators.",
    "The selected weights optimize F1 at a fixed threshold of 0.50.",
    "",
    "EXPERIMENT 29 COMPLETED!"
])

# --------------------------------------------------
# SAVE
# --------------------------------------------------

Path("experiments").mkdir(exist_ok=True)

results_df.to_csv(OUTPUT_FILE, index=False)

with open(REPORT_FILE, "w", encoding="utf-8") as file:
    file.write("\n".join(report))

# --------------------------------------------------
# DISPLAY
# --------------------------------------------------

print("\n" + "\n".join(report))

print("\nFILES SAVED:")
print(OUTPUT_FILE)
print(REPORT_FILE)