import random
import numpy as np
import pandas as pd

from pathlib import Path
from deap import base, creator, tools, algorithms
from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "experiments/ga_predictions_10.csv"

OUTPUT_PATH = PROJECT_ROOT / "experiments/ga_optimized_results_10.txt"

import os

RANDOM_SEED = int(os.environ.get("VERITAS_GA_SEED", 42))

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# Load cached predictions
data = pd.read_csv(DATA_PATH)

y_true = data["actual_label"].to_numpy()

eff_scores = data["efficientnet_probability"].to_numpy()
vit_scores = data["vit_probability"].to_numpy()


# Fitness evaluation
def evaluate(individual):

    eff_weight, threshold = individual

    ensemble_scores = (
        eff_weight * eff_scores
        + (1 - eff_weight) * vit_scores
    )

    predictions = (ensemble_scores >= threshold).astype(int)

    f1 = f1_score(y_true, predictions, zero_division=0)

    balanced_acc = balanced_accuracy_score(
        y_true, predictions
    )

    fitness = (0.5 * f1) + (0.5 * balanced_acc)

    return (fitness,)


# DEAP setup
if not hasattr(creator, "FitnessMaxVERITAS"):
    creator.create(
        "FitnessMaxVERITAS",
        base.Fitness,
        weights=(1.0,)
    )

if not hasattr(creator, "IndividualVERITAS"):
    creator.create(
        "IndividualVERITAS",
        list,
        fitness=creator.FitnessMaxVERITAS
    )


toolbox = base.Toolbox()

toolbox.register(
    "weight",
    random.uniform,
    0.0,
    1.0
)

toolbox.register(
    "threshold",
    random.uniform,
    0.20,
    0.80
)

toolbox.register(
    "individual",
    tools.initCycle,
    creator.IndividualVERITAS,
    (toolbox.weight, toolbox.threshold),
    n=1
)

toolbox.register(
    "population",
    tools.initRepeat,
    list,
    toolbox.individual
)

toolbox.register("evaluate", evaluate)

toolbox.register(
    "mate",
    tools.cxBlend,
    alpha=0.2
)

toolbox.register(
    "mutate",
    tools.mutGaussian,
    mu=0,
    sigma=0.08,
    indpb=0.3
)

toolbox.register(
    "select",
    tools.selTournament,
    tournsize=3
)


# Keep genes inside valid ranges
def bounded_crossover(ind1, ind2):

    tools.cxBlend(ind1, ind2, alpha=0.2)

    for individual in (ind1, ind2):
        individual[0] = np.clip(individual[0], 0.0, 1.0)
        individual[1] = np.clip(individual[1], 0.20, 0.80)

    return ind1, ind2


def bounded_mutation(individual):

    tools.mutGaussian(
        individual,
        mu=0,
        sigma=0.08,
        indpb=0.3
    )

    individual[0] = np.clip(individual[0], 0.0, 1.0)
    individual[1] = np.clip(individual[1], 0.20, 0.80)

    return (individual,)


toolbox.register("mate", bounded_crossover)
toolbox.register("mutate", bounded_mutation)


# Run GA
population = toolbox.population(n=30)

hall_of_fame = tools.HallOfFame(1)

stats = tools.Statistics(
    lambda individual: individual.fitness.values[0]
)

stats.register("avg", np.mean)
stats.register("max", np.max)

print("\nVERITAS GENETIC ALGORITHM")
print("=" * 50)

population, logbook = algorithms.eaSimple(
    population,
    toolbox,
    cxpb=0.7,
    mutpb=0.2,
    ngen=20,
    stats=stats,
    halloffame=hall_of_fame,
    verbose=True
)


# Best solution
best = hall_of_fame[0]

best_weight = best[0]
best_threshold = best[1]

best_scores = (
    best_weight * eff_scores
    + (1 - best_weight) * vit_scores
)

best_predictions = (
    best_scores >= best_threshold
).astype(int)


# Final metrics
accuracy = accuracy_score(y_true, best_predictions)
precision = precision_score(y_true, best_predictions, zero_division=0)
recall = recall_score(y_true, best_predictions, zero_division=0)
f1 = f1_score(y_true, best_predictions, zero_division=0)
balanced_acc = balanced_accuracy_score(y_true, best_predictions)

tn, fp, fn, tp = confusion_matrix(
    y_true,
    best_predictions
).ravel()


# Save report
report = f"""
VERITAS - EXPERIMENT 10
GENETIC ALGORITHM ENSEMBLE OPTIMIZATION
========================================

Dataset records: {len(data)}

OPTIMIZED PARAMETERS
--------------------
EfficientNet weight: {best_weight:.4f}
ViT weight:          {1 - best_weight:.4f}
AI threshold:        {best_threshold:.4f}

PERFORMANCE
-----------
Accuracy:            {accuracy * 100:.2f}%
Precision:           {precision * 100:.2f}%
Recall:              {recall * 100:.2f}%
F1 Score:            {f1 * 100:.2f}%
Balanced Accuracy:   {balanced_acc * 100:.2f}%

CONFUSION MATRIX
----------------
True Negatives:  {tn}
False Positives: {fp}
False Negatives: {fn}
True Positives:  {tp}

FITNESS SCORE
-------------
{best.fitness.values[0]:.6f}

GA CONFIGURATION
----------------
Population: 30
Generations: 20
Crossover probability: 0.7
Mutation probability: 0.2
Random seed: {RANDOM_SEED}

Fitness = 0.5 * F1 + 0.5 * Balanced Accuracy

NOTE
----
Parameters were optimized on the development validation set.
These results are not final independent test performance.
The official validation split remains reserved for final evaluation.
"""

OUTPUT_PATH.write_text(report, encoding="utf-8")

print(report)
print("Report saved:", OUTPUT_PATH)