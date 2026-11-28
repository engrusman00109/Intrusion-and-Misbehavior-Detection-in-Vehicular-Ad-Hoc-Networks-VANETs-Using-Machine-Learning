"""
Main entry point for the VANET Intrusion & Misbehavior Detection research pipeline.
Composes configuration, data loading, feature engineering, preprocessing, baseline &
scratch model training, publication-grade visualization, and real-time V2X simulation.
"""

from config.settings import ProjectConfig
from data.feature_engineer import KinematicFeatureEngineer
from data.loader import VeReMiDataLoader
from evaluation.evaluator import ModelBenchmarkEvaluator
from evaluation.visualizer import BenchmarkVisualizer
from models.baselines import LightGBMDetector, XGBoostDetector
from models.pktcan import PKTCANDetector
from preprocessing.selector import LeakageFreePreprocessor
from simulation.stream_simulator import RealTimeV2XSimulator


class VANETResearchPipeline:
    """Top-level orchestrator composing all modular pipeline components."""

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self.loader = VeReMiDataLoader(config)
        self.engineer = KinematicFeatureEngineer()
        self.preprocessor = LeakageFreePreprocessor(config)
        self.evaluator = ModelBenchmarkEvaluator(config)
        self.visualizer = BenchmarkVisualizer(config)

    def run(self) -> None:
        """Executes the full end-to-end experimental workflow."""
        self.config.initialize_environment()
        print(f"Compute Device: {self.config.device} | Base Dir: {self.config.base_dir}")

        df_json_raw = self.loader.load_json_dataset()
        df_csv_raw = self.loader.load_csv_dataset()

        df_json_feat = self.engineer.transform_json_logs(df_json_raw)
        df_csv_feat = self.engineer.transform_csv_logs(df_csv_raw)

        bundles = self.preprocessor.load_or_prepare_all(df_json_feat, df_csv_feat)
        data_json = bundles["json"]
        data_csv = bundles["csv"]

        json_pktcan = PKTCANDetector(self.config, epochs=self.config.epochs_json)
        json_detectors = [
            XGBoostDetector(self.config),
            LightGBMDetector(self.config),
            json_pktcan,
        ]

        csv_pktcan = PKTCANDetector(self.config, epochs=self.config.epochs_csv)
        csv_detectors = [
            XGBoostDetector(self.config),
            LightGBMDetector(self.config),
            csv_pktcan,
        ]

        res_json = self.evaluator.evaluate_dataset(data_json, "VeReMi JSONs", json_detectors)
        res_csv = self.evaluator.evaluate_dataset(data_csv, "VeReMi Extension CSV", csv_detectors)
        all_results = res_json + res_csv

        summary_df = self.evaluator.build_summary_table(all_results)
        print("
=== CROSS-DATASET BENCHMARK SUMMARY ===")
        print(summary_df.round(4).to_string(index=False))

        exported_figs = self.visualizer.plot_all_research_figures(
            data_json, data_csv, all_results, summary_df
        )
        print("Exported publication-grade figures:")
        for fp in exported_figs:
            print(f"  - {fp}")

        pktcan_json_metrics = [r for r in res_json if "PK-TCAN" in r["Model"]][0]
        simulator = RealTimeV2XSimulator(self.config, json_pktcan)
        simulator.run_stream(
            X_stream=data_json["X_test"],
            y_stream=data_json["y_test"],
            calibrated_tau=pktcan_json_metrics["Calibrated Threshold"],
        )


if __name__ == "__main__":
    pipeline = VANETResearchPipeline(ProjectConfig())
    pipeline.run()
