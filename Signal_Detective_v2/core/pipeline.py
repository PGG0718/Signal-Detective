
"""Main analysis pipeline."""

from data_input.validator import DataValidator
from noise_analysis.analyzer import NoiseAnalyzer
from filter_manager.manager import FilterManager
from evaluation.recommender import FilterRecommender


class AnalysisPipeline:
    """Coordinate validation, noise analysis, and filter recommendation."""

    def __init__(self):
        self.validator = DataValidator()
        self.noise = NoiseAnalyzer()
        self.filters = FilterManager()
        self.recommender = FilterRecommender(self.filters)

    def analyze(self, signal, manual_parameters=None):
        """Run the complete signal analysis pipeline."""

        # 1. Validate input data
        validation_report = self.validator.validate(signal)

        if not validation_report.is_valid:
            error_messages = [
                issue.message
                for issue in validation_report.errors
            ]

            raise ValueError(
                "입력 데이터 검증에 실패했습니다:\n"
                + "\n".join(error_messages)
            )

        # 2. Extract signal and reference data
        time = signal.time
        values = signal.values
        reference = signal.reference

        # 3. Analyze noise characteristics
        try:
            noise_result = self.noise.analyze(
                time,
                values,
            )

        except Exception as error:
            raise RuntimeError(
                f"노이즈 분석 중 오류가 발생했습니다: {error}"
            ) from error

        # 4. Evaluate filters and recommend the best candidate
        try:
            recommendation_result = self.recommender.recommend(
                time,
                values,
                reference,
                manual_parameters,
            )

        except Exception as error:
            raise RuntimeError(
                f"필터 평가 및 추천 중 오류가 발생했습니다: {error}"
            ) from error

        # 5. Collect analysis results
        return {
            "status": "completed",
            "validation": validation_report,
            "noise": noise_result,
            "recommendation": recommendation_result,
            "metadata": {
                "experiment_type": signal.experiment_type,
                "sample_count": signal.sample_count,
                "signal_unit": signal.signal_unit,
                "time_unit": signal.time_unit,
                "reference_available": reference is not None,
            },
        }
    