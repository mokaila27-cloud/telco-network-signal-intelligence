import argparse
import logging

from eda import run_feature_audit
from features import build_hourly_space_weather, merge_and_engineer_features
from ingest import fetch_5g_network_data, fetch_dst_data, fetch_kp_data
from train import train_and_evaluate


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def run_pipeline(
    force_download: bool = False,
    skip_eda: bool = False,
    skip_shap: bool = False,
) -> None:
    logger = logging.getLogger("pipeline")
    logger.info("Starting Telecom & Space Weather DS Pipeline...")

    network_df = fetch_5g_network_data()
    kp_df = fetch_kp_data(force_download=force_download)
    dst_df = fetch_dst_data(force_download=force_download)

    hourly_sw = build_hourly_space_weather(kp_df, dst_df)
    model_df = merge_and_engineer_features(network_df, hourly_sw, save_output=True)

    if not skip_eda:
        run_feature_audit(model_df)

    results_df, shap_result = train_and_evaluate(model_df, run_shap=not skip_shap)
    print("\n=== Model Benchmark Results ===")
    print(results_df.to_string())

    if shap_result and "breach_comparison" in shap_result:
        print("\n=== Top Breach Drivers (Mean |SHAP| on y_test == 0) ===")
        print(shap_result["breach_comparison"].head(8).to_string())

    logger.info("Pipeline completed successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="5G Network KPI & Space Weather SLA Prediction Pipeline"
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download raw Kp and Dst files even if cached locally.",
    )
    parser.add_argument(
        "--skip-shap",
        action="store_true",
        help="Skip computing SHAP feature attribution and plots.",
    )
    parser.add_argument(
        "--skip-eda",
        action="store_true",
        help="Skip generating EDA audit CSVs and correlation heatmaps.",
    )
    args = parser.parse_args()

    setup_logging()
    run_pipeline(force_download=args.force_download, skip_eda=args.skip_eda, skip_shap=args.skip_shap)
