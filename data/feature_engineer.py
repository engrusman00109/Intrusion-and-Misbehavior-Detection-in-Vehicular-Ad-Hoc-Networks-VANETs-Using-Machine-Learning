"""
Physics-informed kinematic and temporal feature engineering module.
Extracts physical consistency residuals from consecutive VANET BSM broadcasts.
"""

import numpy as np
import pandas as pd


class KinematicFeatureEngineer:
    """Computes sequential kinematic, temporal, and sensor-consistency features."""

    @staticmethod
    def transform_json_logs(df_raw: pd.DataFrame) -> pd.DataFrame:
        """Engineers sequential trajectory features for raw VeReMi JSON BSM logs."""
        df = df_raw.copy()
        df.sort_values(by=["source_file", "sender", "rcvTime"], inplace=True)
        df.reset_index(drop=True, inplace=True)
        grp = df.groupby(["source_file", "sender"])

        df["dt"] = grp["rcvTime"].diff()
        df["msg_arrival_freq"] = np.where(df["dt"] > 0, 1.0 / df["dt"], 0.0)
        df["tx_delay"] = df["rcvTime"] - df["sendTime"]

        df["spd_mag"] = np.hypot(df["spd_x"], df["spd_y"])
        df["acl_mag"] = np.hypot(df["acl_x"], df["acl_y"])
        df["pos_noise_mag"] = np.hypot(df["pos_noise_x"], df["pos_noise_y"])
        df["spd_noise_mag"] = np.hypot(df["spd_noise_x"], df["spd_noise_y"])
        df["hed_noise_mag"] = np.hypot(df["hed_noise_x"], df["hed_noise_y"])

        prev_spd_x = grp["spd_x"].shift(1)
        prev_spd_y = grp["spd_y"].shift(1)
        calc_acl_x = (df["spd_x"] - prev_spd_x) / df["dt"]
        calc_acl_y = (df["spd_y"] - prev_spd_y) / df["dt"]
        df["calc_acl_mag"] = np.hypot(calc_acl_x, calc_acl_y)
        df["acl_discrepancy"] = np.abs(df["acl_mag"] - df["calc_acl_mag"])

        df["heading_angle"] = np.arctan2(df["hed_y"], df["hed_x"])
        raw_hed_delta = grp["heading_angle"].diff()
        df["heading_delta"] = np.arctan2(np.sin(raw_hed_delta), np.cos(raw_hed_delta))
        df["abs_heading_delta"] = np.abs(df["heading_delta"])

        vel_angle = np.arctan2(df["spd_y"], df["spd_x"])
        vh_diff = df["heading_angle"] - vel_angle
        df["vel_hed_misalignment"] = np.abs(np.arctan2(np.sin(vh_diff), np.cos(vh_diff)))

        prev_pos_x = grp["pos_x"].shift(1)
        prev_pos_y = grp["pos_y"].shift(1)
        actual_disp = np.hypot(df["pos_x"] - prev_pos_x, df["pos_y"] - prev_pos_y)
        exp_pos_x = prev_pos_x + prev_spd_x * df["dt"]
        exp_pos_y = prev_pos_y + prev_spd_y * df["dt"]

        df["euclid_pos_discrepancy"] = np.hypot(df["pos_x"] - exp_pos_x, df["pos_y"] - exp_pos_y)
        df["implied_speed"] = np.where(df["dt"] > 0, actual_disp / df["dt"], 0.0)
        df["speed_pos_discrepancy"] = np.abs(df["spd_mag"] - df["implied_speed"])

        df["target"] = (df["attack_code"] > 0).astype(int)
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(subset=["dt", "euclid_pos_discrepancy"], inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df

    @staticmethod
    def transform_csv_logs(df_raw: pd.DataFrame) -> pd.DataFrame:
        """Engineers physical consistency and stream-level kinematic features for the Extension CSV."""
        df = df_raw.copy()
        df.sort_values(by=["attack_type", "rcvTime"], inplace=True)
        df.reset_index(drop=True, inplace=True)

        df["spd_mag"] = np.hypot(df["spd_0"], df["spd_1"])
        df["acl_mag"] = np.hypot(df["acl_0"], df["acl_1"])
        df["pos_noise_mag"] = np.hypot(df["pos_noise_0"], df["pos_noise_1"])
        df["spd_noise_mag"] = np.hypot(df["spd_noise_0"], df["spd_noise_1"])
        df["hed_noise_mag"] = np.hypot(df["hed_noise_0"], df["hed_noise_1"])

        df["heading_angle"] = np.arctan2(df["hed_1"], df["hed_0"])
        vel_angle = np.arctan2(df["spd_1"], df["spd_0"])
        vh_diff = df["heading_angle"] - vel_angle
        df["vel_hed_misalignment"] = np.abs(np.arctan2(np.sin(vh_diff), np.cos(vh_diff)))

        grp = df.groupby("attack_type")
        df["dt"] = grp["rcvTime"].diff().fillna(0.1)
        df["msg_arrival_freq"] = np.where(df["dt"] > 0, 1.0 / df["dt"], 0.0)
        prev_pos_0 = grp["pos_0"].shift(1).fillna(df["pos_0"])
        prev_pos_1 = grp["pos_1"].shift(1).fillna(df["pos_1"])
        prev_spd_0 = grp["spd_0"].shift(1).fillna(df["spd_0"])
        prev_spd_1 = grp["spd_1"].shift(1).fillna(df["spd_1"])

        exp_pos_0 = prev_pos_0 + prev_spd_0 * df["dt"]
        exp_pos_1 = prev_pos_1 + prev_spd_1 * df["dt"]
        df["euclid_pos_discrepancy"] = np.hypot(df["pos_0"] - exp_pos_0, df["pos_1"] - exp_pos_1)
        df["acl_discrepancy"] = np.abs(
            df["acl_mag"]
            - np.hypot(
                (df["spd_0"] - prev_spd_0) / np.maximum(df["dt"], 1e-3),
                (df["spd_1"] - prev_spd_1) / np.maximum(df["dt"], 1e-3),
            )
        )
        raw_hed_delta = grp["heading_angle"].diff().fillna(0.0)
        df["abs_heading_delta"] = np.abs(np.arctan2(np.sin(raw_hed_delta), np.cos(raw_hed_delta)))

        df["target"] = df["attack"].astype(int)
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.fillna(0.0, inplace=True)
        return df
