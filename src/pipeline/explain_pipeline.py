
from src.components.model_explainer import ModelExplainer
from src.pipeline.predict_pipeline import CustomData


if __name__ == "__main__":

    # Student input
    custom_data = CustomData(
        study_hours=6,
        attendance=85,
        sleep_hours=7,
        internet_usage=4,
        assignments_completed=9,
        previous_score=75
    )

    student_data = custom_data.get_data_as_dataframe()

    # Explain prediction
    explainer = ModelExplainer()

    result = explainer.explain_prediction(student_data)

    print("\nPrediction:", result["prediction"])

    print("\nBase Value:", result["base_value"])

    print("\nFeature-wise Explanation:")

    print(result["feature_importance"].to_string(index=False))
