
"""Select the appropriate evaluation method."""

from evaluation.metrics import (
    reference_metrics,
    reference_independent_metrics,
)


class Evaluator:
    """Evaluate filter performance based on reference availability."""

    def evaluate(self, measured, filtered, reference=None):
        if reference is not None:
            return reference_metrics(
                reference,
                measured,
                filtered,
            )

        return reference_independent_metrics(
            measured,
            filtered,
        )
