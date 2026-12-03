import logging
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import shap

from config import REPORTS_DIR, TARGET_COL

logger = logging.getLogger(__name__)


def compute_shap_analysis(
    pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path = REPORTS_DIR,
    save_plots: bool = True,
    max_display: int = 12,
) -> dict:
    """
    Compute SHAP values for a fitted sklearn Pipeline containing 'preprocessor'
    and a tree/linear estimator, plus breach-row (y == 0) attribution comparison.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["classifier"]

    X_test_trans = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()
    X_test_df = pd.DataFrame(X_test_trans, columns=feature_names, index=X_test.index)

    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer(X_test_df)

    # Handle binary/3D SHAP outputs if returned as (n_samples, n_features, n_classes)
    values = shap_values.values
    if values.ndim == 3:
        # Class 1 ("sla_compliant" == 1) index; negative SHAP pushes toward 0 (breach)
        class_idx = 1 if values.shape[2] > 1 else 0
        values_c1 = values[:, :, class_idx]
        base_vals = shap_values.base_values
        base_c1 = base_vals[:, class_idx] if getattr(base_vals, "ndim", 0) > 1 else base_vals
        shap_exp = shap.Explanation(
            values=values_c1,
            base_values=base_c1,
            data=X_test_df.values,
            feature_names=list(feature_names),
        )
    else:
        shap_exp = shap_values

    shap_abs = pd.DataFrame(
        abs(shap_exp.values), columns=feature_names, index=X_test.index
    )
    breach_mask = y_test.loc[X_test.index] == 0

    comparison = pd.DataFrame(
        {
            "mean_abs_shap_all": shap_abs.mean(),
            "mean_abs_shap_breaches_c0": shap_abs.loc[breach_mask].mean()
            if breach_mask.any()
            else 0.0,
        }
    )
    comparison["breach_vs_all_ratio"] = (
        comparison["mean_abs_shap_breaches_c0"]
        / comparison["mean_abs_shap_all"].replace(0, float("nan"))
    ).round(2)
    comparison = comparison.sort_values("mean_abs_shap_breaches_c0", ascending=False)

    csv_path = output_dir / "shap_breach_attribution.csv"
    comparison.to_csv(csv_path)
    logger.info("Saved SHAP breach attribution table to %s", csv_path)

    if save_plots:
        plt.figure()
        shap.plots.beeswarm(shap_exp, max_display=max_display, show=False)
        plt.title(f"SHAP Beeswarm ({TARGET_COL}: + pushes to 1, - pushes to 0)")
        plt.tight_layout()
        beeswarm_path = output_dir / "shap_beeswarm.png"
        plt.savefig(beeswarm_path, dpi=150)
        plt.close()

        if breach_mask.any():
            first_breach_pos = int(
                list(X_test.index).index(X_test.index[breach_mask][0])
            )
            plt.figure()
            shap.plots.waterfall(
                shap_exp[first_breach_pos], max_display=min(10, max_display), show=False
            )
            plt.title(f"SHAP Waterfall — Breach Row (pos={first_breach_pos})")
            plt.tight_layout()
            waterfall_path = output_dir / "shap_waterfall_breach.png"
            plt.savefig(waterfall_path, dpi=150)
            plt.close()

    return {
        "shap_explanation": shap_exp,
        "breach_comparison": comparison,
    }
