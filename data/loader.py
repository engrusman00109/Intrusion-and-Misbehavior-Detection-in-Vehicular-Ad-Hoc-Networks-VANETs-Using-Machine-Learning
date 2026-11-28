"""
Multi-source dataset loader for VANET Basic Safety Message (BSM) logs.
Handles balanced scenario sampling from raw VeReMi JSON traces and chunked CSV ingestion.
"""

import glob
import json
import os
import re
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from config.settings import ProjectConfig


class VeReMiDataLoader:
    """Loads and normalizes raw VeReMi JSON logs and VeReMi Extension CSV datasets."""

    VECTOR_COLUMNS: List[str] = [
        "pos",
        "pos_noise",
        "spd",
        "spd_noise",
        "acl",
        "acl_noise",
        "hed",
        "hed_noise",
    ]

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config

    def discover_files(self) -> Dict[str, List[str]]:
        """Discovers all traceJSON log files and extension CSV files in the project directory."""
        trace_files = sorted(
            glob.glob(os.path.join(self.config.veremi_dir, "**", "traceJSON-*.json"), recursive=True)
        )
        csv_files = sorted(
            glob.glob(os.path.join(self.config.ext_dir, "**", "*.csv"), recursive=True)
        )
        return {"json_files": trace_files, "csv_files": csv_files}

    def load_json_dataset(self, max_files_per_scenario: Optional[int] = None) -> pd.DataFrame:
        """Loads incoming neighbor BSMs (type == 3) across scenario subfolders with balanced sampling."""
        limit = (
            max_files_per_scenario
            if max_files_per_scenario is not None
            else self.config.max_files_per_scenario
        )
        discovered = self.discover_files()["json_files"]
        if not discovered:
            raise FileNotFoundError(f"No traceJSON files found in {self.config.veremi_dir}")

        scenario_buckets: Dict[str, List[str]] = {}
        for fp in discovered:
            scenario = fp.replace(self.config.veremi_dir + os.sep, "").split(os.sep)[0]
            scenario_buckets.setdefault(scenario, []).append(fp)

        rng = np.random.RandomState(self.config.seed)
        selected_files: List[str] = []
        for _, fps in scenario_buckets.items():
            if limit is not None:
                chosen = rng.choice(fps, size=min(limit, len(fps)), replace=False)
                selected_files.extend(chosen.tolist())
            else:
                selected_files.extend(fps)

        records: List[dict] = []
        for fp in selected_files:
            fname = os.path.basename(fp)
            scenario = fp.replace(self.config.veremi_dir + os.sep, "").split(os.sep)[0]
            match = re.search(r"-A(\d+)-", fname)
            attack_code = int(match.group(1)) if match else -1

            with open(fp, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    if row.get("type") == 3:
                        row["scenario"] = scenario
                        row["attack_code"] = attack_code
                        row["source_file"] = fname
                        records.append(row)

        df = pd.DataFrame(records)
        return self._expand_vector_columns(df)

    def _expand_vector_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Splits 3-element list columns (x, y, z) into dedicated numeric columns."""
        for col in self.VECTOR_COLUMNS:
            if col in df.columns:
                expanded = pd.DataFrame(
                    df[col]
                    .apply(lambda v: v if isinstance(v, list) and len(v) == 3 else [0.0, 0.0, 0.0])
                    .tolist(),
                    columns=[f"{col}_x", f"{col}_y", f"{col}_z"],
                    index=df.index,
                )
                df = pd.concat([df.drop(columns=[col]), expanded], axis=1)
        return df

    def load_csv_dataset(self, nrows: Optional[int] = None) -> pd.DataFrame:
        """Loads the VeReMi Extension CSV dataset safely with optional row chunking."""
        row_limit = nrows if nrows is not None else self.config.csv_row_limit
        csv_files = self.discover_files()["csv_files"]
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {self.config.ext_dir}")

        df = pd.read_csv(csv_files[0], nrows=row_limit, low_memory=False)
        if "Unnamed: 0" in df.columns:
            df.drop(columns=["Unnamed: 0"], inplace=True)
        return df
