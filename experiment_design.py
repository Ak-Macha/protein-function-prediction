"""Shared naming and configuration for the matched factorial experiment."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Experiment:
    name: str
    classifier: str
    representation: str | None


CLASSIFIERS = {
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
    "mlp": "Shallow MLP",
}

REPRESENTATIONS = {
    "composition": "Sequence composition",
    "esm": "ESM-2",
    "structure": "AlphaFold",
    "combined": "Sequence + AlphaFold",
}

FEATURE_DIMENSIONS = {"composition": 421, "esm": 320, "structure": 15, "combined": 436}

# Preserve all eight historical names. New experiments use explicit names.
LEGACY_NAMES = {
    ("composition", classifier): classifier for classifier in CLASSIFIERS
}
LEGACY_NAMES.update({
    ("esm", "logistic_regression"): "esm2",
    ("structure", "logistic_regression"): "structure",
    ("combined", "logistic_regression"): "composition_plus_structure",
})


def experiment_name(representation, classifier):
    return LEGACY_NAMES.get(
        (representation, classifier), f"{representation}_{classifier}"
    )


def experiments():
    """One feature-independent baseline, then 4 x 4 learned models."""
    return [Experiment("training_frequency", "frequency", None)] + [
        Experiment(experiment_name(rep, clf), clf, rep)
        for rep in REPRESENTATIONS
        for clf in CLASSIFIERS
    ]


def display_name(experiment):
    if experiment.representation is None:
        return "Naive baseline"
    return (f"{REPRESENTATIONS[experiment.representation]} + "
            f"{CLASSIFIERS[experiment.classifier]}")
