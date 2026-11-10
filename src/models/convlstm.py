"""ConvLSTM Spatiotemporal Forecasting Backbone for X-ETG.

Implements the neural transition model f_theta(X_t) predicting 15-min radar field increments:
  Delta R_hat_t = f_theta(X_t),  R_hat_{t+1} = R_t + Delta R_hat_t
rolled out recursively over K=12 lead steps (0-3 hour horizon).

Input state X_t combines:
- 8 historical radar frames x 3 dual-pol channels (Z_H, Z_DR, K_DP)
- ERA5 atmospheric context fields (temperature, humidity, winds, geopotential across pressure levels + surface indicators)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvLSTMCell(nn.Module):
    """Convolutional LSTM cell with 2D spatial gating."""

    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2

        self.conv = nn.Conv2d(
            in_channels=in_channels + hidden_channels,
            out_channels=4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=True,
        )

    def forward(self, x: torch.Tensor, h_c: tuple[torch.Tensor, torch.Tensor] = None):
        batch_size, _, height, width = x.shape
        if h_c is None:
            h = torch.zeros(batch_size, self.hidden_channels, height, width, device=x.device, dtype=x.dtype)
            c = torch.zeros(batch_size, self.hidden_channels, height, width, device=x.device, dtype=x.dtype)
        else:
            h, c = h_c

        combined = torch.cat([x, h], dim=1)
        gates = self.conv(combined)
        i_gate, f_gate, o_gate, g_gate = torch.chunk(gates, 4, dim=1)

        i = torch.sigmoid(i_gate)
        f = torch.sigmoid(f_gate)
        o = torch.sigmoid(o_gate)
        g = torch.tanh(g_gate)

        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)

        return h_next, c_next


class ConvLSTMForecaster(nn.Module):
    """Multi-layer ConvLSTM Encoder-Decoder for multi-step precipitation nowcasting."""

    def __init__(
        self,
        radar_channels: int = 3,
        atm_channels: int = 72,
        hidden_channels: int = 64,
        out_channels: int = 3,
        num_layers: int = 2,
        forecast_steps: int = 12,
    ):
        super().__init__()
        self.radar_channels = radar_channels
        self.atm_channels = atm_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.forecast_steps = forecast_steps

        # Input feature encoder: projects radar frame + atmospheric context
        total_in = radar_channels + atm_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(total_in, hidden_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )

        # Recurrent ConvLSTM layers
        self.cells = nn.ModuleList([
            ConvLSTMCell(hidden_channels, hidden_channels, kernel_size=3)
            for _ in range(num_layers)
        ])

        # Output projection predicting incremental change Delta R
        self.decoder = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=3, padding=1),
        )

        # Precipitation rate projection (converts Z_H to rain rate / QPE mm)
        self.qpe_head = nn.Sequential(
            nn.Conv2d(out_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.ReLU(),  # Physical non-negativity constraint
        )

    def encode_history(self, radar_history: torch.Tensor, atm_context: torch.Tensor):
        """Processes 8 radar history frames with static atmospheric context."""
        # radar_history: (B, 8, 3, H, W)
        # atm_context: (B, 72, H, W)
        batch_size, num_frames, _, h, w = radar_history.shape

        h_states = [None] * self.num_layers
        c_states = [None] * self.num_layers

        for t in range(num_frames):
            frame = radar_history[:, t]
            feat_in = torch.cat([frame, atm_context], dim=1)
            enc_feat = self.encoder(feat_in)

            cur_input = enc_feat
            for layer_idx in range(self.num_layers):
                h, c = self.cells[layer_idx](cur_input, (h_states[layer_idx], c_states[layer_idx]) if h_states[layer_idx] is not None else None)
                h_states[layer_idx] = h
                c_states[layer_idx] = c
                cur_input = h

        return h_states, c_states

    def forward(
        self,
        radar_history: torch.Tensor,
        atm_context: torch.Tensor,
        num_steps: int = None,
    ):
        """Rolls out multi-step forecast recursively.

        Returns:
            radar_forecasts: (B, K, 3, H, W)
            precip_forecasts: (B, K, H, W)
            delta_increments: (B, K, 3, H, W)
        """
        if num_steps is None:
            num_steps = self.forecast_steps

        h_states, c_states = self.encode_history(radar_history, atm_context)

        # Current observed state at t_0 is last history frame
        cur_radar = radar_history[:, -1]

        radar_forecasts = []
        precip_forecasts = []
        delta_increments = []

        for step in range(num_steps):
            feat_in = torch.cat([cur_radar, atm_context], dim=1)
            enc_feat = self.encoder(feat_in)

            cur_input = enc_feat
            for layer_idx in range(self.num_layers):
                h, c = self.cells[layer_idx](cur_input, (h_states[layer_idx], c_states[layer_idx]))
                h_states[layer_idx] = h
                c_states[layer_idx] = c
                cur_input = h

            # Predict 15-min increment Delta R
            delta_r = self.decoder(h_states[-1])
            next_radar = cur_radar + delta_r

            # Physical bounding
            next_radar_clamped = torch.stack([
                torch.clamp(next_radar[:, 0], -10.0, 80.0),  # ZH [dBZ]
                torch.clamp(next_radar[:, 1], -8.0, 8.0),    # ZDR [dB]
                torch.clamp(next_radar[:, 2], 0.0, 15.0),    # KDP [deg/km]
            ], dim=1)

            # Predict precipitation accumulation (mm)
            qpe = self.qpe_head(next_radar_clamped).squeeze(1)

            radar_forecasts.append(next_radar_clamped)
            precip_forecasts.append(qpe)
            delta_increments.append(delta_r)

            # State recurrence
            cur_radar = next_radar_clamped

        return (
            torch.stack(radar_forecasts, dim=1),
            torch.stack(precip_forecasts, dim=1),
            torch.stack(delta_increments, dim=1),
        )

