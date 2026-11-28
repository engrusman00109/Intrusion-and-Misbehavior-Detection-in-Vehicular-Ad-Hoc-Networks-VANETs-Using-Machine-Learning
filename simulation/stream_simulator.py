"""
Real-time V2X Basic Safety Message (BSM) streaming simulator.
Replays incoming packets through a sliding FIFO buffer and evaluates OBU inference latency.
"""

from collections import deque
import time
from typing import Any, Dict, List
import numpy as np
import torch
from config.settings import ProjectConfig
from models.pktcan import PKTCANDetector


class RealTimeV2XSimulator:
    """Simulates real-time On-Board Unit (OBU) packet-by-packet intrusion detection."""

    def __init__(self, config: ProjectConfig, detector: PKTCANDetector) -> None:
        self.config = config
        self.detector = detector

    def run_stream(
        self,
        X_stream: np.ndarray,
        y_stream: np.ndarray,
        calibrated_tau: float,
    ) -> Dict[str, Any]:
        if self.detector.model is None:
            raise RuntimeError("PKTCANDetector model must be loaded before streaming.")

        self.detector.model.eval()
        window_buffer: deque = deque(maxlen=self.config.window_len)
        latencies: List[float] = []
        alerts: List[tuple] = []

        max_pkts = min(self.config.sim_max_packets, len(X_stream))
        print(f"
Starting Real-Time V2X BSM Stream Simulation (Threshold tau = {calibrated_tau:.4f})...")

        with torch.no_grad():
            for pkt_idx in range(max_pkts):
                pkt = X_stream[pkt_idx]
                true_label = int(y_stream[pkt_idx])

                while len(window_buffer) < self.config.window_len:
                    window_buffer.append(pkt)
                window_buffer.append(pkt)

                seq_tensor = (
                    torch.tensor(np.array(window_buffer, dtype=np.float32))
                    .unsqueeze(0)
                    .to(self.config.device)
                )

                t0 = time.perf_counter()
                prob = torch.sigmoid(self.detector.model(seq_tensor)).item()
                lat_ms = (time.perf_counter() - t0) * 1000.0
                latencies.append(lat_ms)

                if prob >= calibrated_tau and len(alerts) < 8:
                    alerts.append((pkt_idx, prob, true_label, lat_ms))

        for pkt_id, p, gt, lat in alerts:
            status = "TRUE POSITIVE (Attack Blocked)" if gt == 1 else "FALSE ALARM"
            print(
                f"  [Packet #{pkt_id:04d}] Prob: {p:.4f} | Ground Truth: {gt} ({status}) | Latency: {lat:.3f} ms"
            )

        mean_lat = float(np.mean(latencies))
        p99_lat = float(np.percentile(latencies, 99))
        print(f"Simulation Complete ({len(latencies)} packets):")
        print(f"  Mean Streaming Latency: {mean_lat:.3f} ms/packet")
        print(f"  P99 Streaming Latency:  {p99_lat:.3f} ms/packet")

        return {
            "alerts": alerts,
            "mean_latency_ms": mean_lat,
            "p99_latency_ms": p99_lat,
        }
