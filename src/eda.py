import logging
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import REPORTS_DIR, TARGET_COL

logger = logging.getLogger(__name__)


def run_feature_audit(
    model_df: pd.DataFrame, high_corr_threshold: float = 0.75
) -> dict:
    """
    Generate summary audit statistics, target correlations, covariance matrix,
    and save a correlation heatmap to reports/.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame(
        {
            "dtype": model_df.dtypes.astype(str),
            "n_missing": model_df.isna().sum(),
            "pct_missing": (model_df.isna().mean() * 100).round(2),
            "n_unique": model_df.nunique(dropna=True),
        }
    )
    summary.to_csv(REPORTS_DIR / "feature_audit_summary.csv")

    exclude_cols = {
        "timestamp",
        "timestamp_utc",
        "cell_id",
        "cell_type",
        "slice_type",
        TARGET_COL,
    }
    num_features = [
        c
        for c in model_df.select_dtypes(include="number").columns
        if c not in exclude_cols
    ]

    corr_matrix = model_df[num_features + [TARGET_COL]].corr()
    target_corr = corr_matrix[TARGET_COL].sort_values(ascending=False)
    logger.info("Top correlations with %s:\n%s", TARGET_COL, target_corr.head(5))

    # Identify collinear pairs
    high_corr_pairs = []
    for i, col1 in enumerate(num_features):
        for j, col2 in enumerate(num_features):
            if i >= j:
                continue
            val = corr_matrix.loc[col1, col2]
            if abs(val) > high_corr_threshold:
                high_corr_pairs.append((col1, col2, round(float(val), 4)))

    logger.info(
        "Collinear pairs (|r| > %.2f): %s", high_corr_threshold, high_corr_pairs
    )

    # Save Correlation Heatmap
    plt.figure(figsize=(12, 10))
    sns.heatmap(model_df.corr(numeric_only=True), annot=False, cmap="coolwarm", center=0)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    heatmap_path = REPORTS_DIR / "correlation_heatmap.png"
    plt.savefig(heatmap_path, dpi=150)
    plt.close()
    logger.info("Saved correlation heatmap to %s", heatmap_path)

    return {
        "summary": summary,
        "target_corr": target_corr,
        "high_corr_pairs": high_corr_pairs,
    }
