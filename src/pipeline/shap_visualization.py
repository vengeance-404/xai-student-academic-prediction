
import matplotlib.pyplot as plt
import shap

from src.components.model_explainer import ModelExplainer
from src.pipeline.predict_pipeline import CustomData


if __name__ == "__main__":

    # 1. Student details
    custom_data = CustomData(
        study_hours=6,
        attendance=85,
        sleep_hours=7,
        internet_usage=4,
        assignments_completed=9,
        previous_score=75
    )

    student_data = custom_data.get_data_as_dataframe()

    # 2. Generate SHAP explanation
    explainer = ModelExplainer()

    result = explainer.explain_prediction(student_data)

    # 3. Display prediction
    print("\nPrediction:", result["prediction"])

    # 4. Generate waterfall plot
    shap.waterfall_plot(
        result["shap_explanation"],
        show=False
    )

    plt.title(
        f"SHAP Explanation - {result['prediction']}"
    )

    plt.tight_layout()

    # 5. Save plot
    plt.savefig(
        "artifacts/shap_waterfall.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print("\nSHAP Waterfall Plot saved successfully!")
