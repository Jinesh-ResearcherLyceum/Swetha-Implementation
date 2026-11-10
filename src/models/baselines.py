"""Baseline Precipitation Nowcasting Models.

Implements:
1. PersistenceBaseline: Eulerian persistence holding last radar frame constant.
2. PySTEPSBaseline: Lagrangian advection using dense optical flow and backward warping.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PersistenceBaseline(nn.Module):
    """Eulerian Persistence Baseline.
    
    Replicates the last observed radar frame across all K lead steps.
    Applies Marshall-Palmer Z-R conversion to generate precipitation fields.
    """

    def __init__(self, qpe_head: nn.Module = None):
        super().__init__()
        self.qpe_head = qpe_head

    def forward(self, radar_history: torch.Tensor, forecast_steps: int = 12):
        last_frame = radar_history[:, -1:]  # (B, 1, C, H, W)
        radar_forecast = last_frame.repeat(1, forecast_steps, 1, 1, 1)

        if self.qpe_head is not None:
            b, k, c, h, w = radar_forecast.shape
            flat_radar = radar_forecast.view(b * k, c, h, w)
            precip_flat = self.qpe_head(flat_radar).squeeze(1)
            precip_forecast = precip_flat.view(b, k, h, w)
        else:
            zh_dbz = radar_forecast[:, :, 0]
            zh_linear = torch.pow(10.0, zh_dbz / 10.0)
            precip_rate = torch.pow(torch.clamp(zh_linear, min=0.0) / 200.0, 1.0 / 1.6)
            precip_forecast = precip_rate * 0.25

        return radar_forecast, precip_forecast


class PySTEPSBaseline(nn.Module):
    """pySTEPS-style Lagrangian Advection Nowcasting Baseline."""

    def __init__(self, extrapolation_method: str = "semi_lagrangian"):
        super().__init__()
        self.extrapolation_method = extrapolation_method

    def estimate_flow(self, frame1: torch.Tensor, frame2: torch.Tensor):
        B, C, H, W = frame1.shape
        dx = (frame2[:, :, :, 2:] - frame2[:, :, :, :-2]) / 2.0
        dy = (frame2[:, :, 2:, :] - frame2[:, :, :-2, :]) / 2.0
        dt = frame2 - frame1

        dx = F.pad(dx, (1, 1, 0, 0), mode="replicate")
        dy = F.pad(dy, (0, 0, 1, 1), mode="replicate")

        denom = dx**2 + dy**2 + 1e-4
        u = - (dt * dx) / denom
        v = - (dt * dy) / denom

        u = torch.clamp(u, -10.0, 10.0)
        v = torch.clamp(v, -10.0, 10.0)
        return torch.cat([u, v], dim=1)

    def warp(self, img: torch.Tensor, flow: torch.Tensor):
        B, C, H, W = img.shape
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=img.device),
                                torch.linspace(-1, 1, W, device=img.device),
                                indexing="ij")
        grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).repeat(B, 1, 1, 1)

        flow_norm_x = (flow[:, 0] / (W / 2.0)).unsqueeze(-1)
        flow_norm_y = (flow[:, 1] / (H / 2.0)).unsqueeze(-1)
        grid_warped = grid - torch.cat([flow_norm_x, flow_norm_y], dim=-1)

        return F.grid_sample(img, grid_warped, mode="bilinear", padding_mode="border", align_corners=True)

    def forward(self, radar_history: torch.Tensor, forecast_steps: int = 12):
        B, T_in, C, H, W = radar_history.shape
        assert T_in >= 2, "PySTEPS advection requires at least 2 historical frames"

        frame_prev = radar_history[:, -2]
        frame_curr = radar_history[:, -1]

        flow = self.estimate_flow(frame_prev[:, 0:1], frame_curr[:, 0:1])

        forecast_frames = []
        current_state = frame_curr.clone()

        for step in range(1, forecast_steps + 1):
            current_state = self.warp(current_state, flow)
            forecast_frames.append(current_state)

        radar_forecast = torch.stack(forecast_frames, dim=1)

        zh_dbz = radar_forecast[:, :, 0]
        zh_linear = torch.pow(10.0, torch.clamp(zh_dbz, 0.0, 80.0) / 10.0)
        precip_rate = torch.pow(zh_linear / 200.0, 1.0 / 1.6)
        precip_forecast = precip_rate * 0.25

        return radar_forecast, precip_forecast


__all__ = ["PersistenceBaseline", "PySTEPSBaseline"]

