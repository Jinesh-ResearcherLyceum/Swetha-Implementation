"""Benchmark Deep Learning Precipitation Nowcasting Models.

Consolidates SOTA deep learning baselines evaluated in the paper:
1. DiffCast (Conditional Spatiotemporal Diffusion)
2. Earthformer (Space-Time Cuboid Transformer)
3. NowcastNet (Evolution + Generative Physics Network)
4. UNet3D / UNet3DForecaster (3D Spatio-Temporal U-Net Backbone)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. DIFFCAST
# ==============================================================================
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor):
        device = t.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = t[:, None] * embeddings[None, :]
        return torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)


class DiffusionUNetBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.time_mlp = nn.Linear(time_dim, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(8, out_ch)
        self.act = nn.SiLU()

    def forward(self, x, t_emb):
        h = self.act(self.norm(self.conv1(x)))
        h = h + self.time_mlp(t_emb)[:, :, None, None]
        h = self.act(self.norm(self.conv2(h)))
        return h


class DiffCast(nn.Module):
    """Conditional score-based diffusion model for spatiotemporal nowcasting."""

    def __init__(
        self,
        in_channels: int = 4,
        time_dim: int = 64,
        base_channels: int = 32,
        forecast_steps: int = 12,
        num_timesteps: int = 10
    ):
        super().__init__()
        self.in_channels = in_channels
        self.forecast_steps = forecast_steps
        self.num_timesteps = num_timesteps
        self.time_dim = time_dim

        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
        )

        self.cond_encoder = nn.Sequential(
            nn.Conv2d(8 * 3, base_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, base_channels),
            nn.SiLU()
        )

        self.down = DiffusionUNetBlock(3 + base_channels, base_channels * 2, time_dim)
        self.mid = DiffusionUNetBlock(base_channels * 2, base_channels * 2, time_dim)
        self.up = DiffusionUNetBlock(base_channels * 2, base_channels, time_dim)

        self.out_radar = nn.Conv2d(base_channels, 3, kernel_size=3, padding=1)
        self.qpe_head = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.ReLU()
        )

    def denoise_step(self, x_t: torch.Tensor, cond: torch.Tensor, t: torch.Tensor):
        t_emb = self.time_embed(t)
        x_in = torch.cat([x_t, cond], dim=1)
        h1 = self.down(x_in, t_emb)
        h2 = self.mid(h1, t_emb)
        h3 = self.up(h2, t_emb)
        return self.out_radar(h3)

    def forward(self, radar_history: torch.Tensor, forecast_steps: int = 12):
        B, T_in, C, H, W = radar_history.shape
        flat_hist = radar_history.view(B, T_in * C, H, W)
        cond = self.cond_encoder(flat_hist)

        radar_preds = []
        precip_preds = []
        last_radar = radar_history[:, -1]
        current_state = last_radar

        for step in range(forecast_steps):
            x_t = current_state + 0.05 * torch.randn_like(current_state)
            for t_val in reversed(range(self.num_timesteps)):
                t_tensor = torch.full((B,), t_val, device=radar_history.device, dtype=torch.long)
                noise_pred = self.denoise_step(x_t, cond, t_tensor)
                x_t = x_t - (0.1 / self.num_timesteps) * noise_pred

            delta = self.out_radar(self.up(self.mid(self.down(torch.cat([x_t, cond], dim=1), self.time_embed(torch.zeros(B, device=radar_history.device, dtype=torch.long))), self.time_embed(torch.zeros(B, device=radar_history.device, dtype=torch.long))), self.time_embed(torch.zeros(B, device=radar_history.device, dtype=torch.long))))
            current_state = current_state + delta
            radar_preds.append(current_state)
            qpe = self.qpe_head(current_state).squeeze(1)
            precip_preds.append(qpe)

        radar_forecast = torch.stack(radar_preds, dim=1)
        precip_forecast = torch.stack(precip_preds, dim=1)
        return radar_forecast, precip_forecast


# ==============================================================================
# 2. EARTHFORMER
# ==============================================================================
class CuboidSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int = 4):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(self, x: torch.Tensor):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class EarthformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int = 4, mlp_ratio: float = 2.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = CuboidSelfAttention(embed_dim, num_heads)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim)
        )

    def forward(self, x: torch.Tensor):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class Earthformer(nn.Module):
    """Space-Time Cuboid Attention Transformer for precipitation nowcasting."""

    def __init__(
        self,
        in_channels: int = 3,
        embed_dim: int = 64,
        num_blocks: int = 3,
        forecast_steps: int = 12
    ):
        super().__init__()
        self.forecast_steps = forecast_steps
        self.patch_embed = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim, kernel_size=4, stride=4),
            nn.GroupNorm(8, embed_dim),
            nn.GELU()
        )
        self.blocks = nn.ModuleList([
            EarthformerBlock(embed_dim) for _ in range(num_blocks)
        ])
        self.head_radar = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, in_channels, kernel_size=4, stride=4),
            nn.Tanh()
        )
        self.qpe_head = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.ReLU()
        )

    def forward(self, radar_history: torch.Tensor, forecast_steps: int = 12):
        B, T_in, C, H, W = radar_history.shape
        last_frame = radar_history[:, -1]
        x_emb = self.patch_embed(last_frame)
        B, C_emb, H_p, W_p = x_emb.shape

        x_tokens = x_emb.flatten(2).transpose(1, 2)
        for block in self.blocks:
            x_tokens = block(x_tokens)

        x_feat = x_tokens.transpose(1, 2).reshape(B, C_emb, H_p, W_p)
        delta_frame = self.head_radar(x_feat)

        radar_preds = []
        precip_preds = []
        current = last_frame

        for _ in range(forecast_steps):
            current = current + delta_frame
            radar_preds.append(current)
            qpe = self.qpe_head(current).squeeze(1)
            precip_preds.append(qpe)

        radar_forecast = torch.stack(radar_preds, dim=1)
        precip_forecast = torch.stack(precip_preds, dim=1)
        return radar_forecast, precip_forecast


# ==============================================================================
# 3. NOWCASTNET
# ==============================================================================
class EvolutionBlock(nn.Module):
    def __init__(self, in_channels: int, hidden_dim: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_dim, 2, kernel_size=3, padding=1)
        )

    def forward(self, x: torch.Tensor):
        return self.conv(x)


class GenerativeResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor):
        return x + self.conv2(self.act(self.conv1(x)))


class NowcastNet(nn.Module):
    """NowcastNet Evolution + Generative Network architecture."""

    def __init__(
        self,
        in_channels: int = 3,
        hidden_dim: int = 32,
        forecast_steps: int = 12
    ):
        super().__init__()
        self.forecast_steps = forecast_steps
        self.evolution_net = EvolutionBlock(in_channels * 2, hidden_dim)
        self.gen_blocks = nn.Sequential(
            nn.Conv2d(in_channels + 2, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            GenerativeResidualBlock(hidden_dim),
            nn.Conv2d(hidden_dim, in_channels, kernel_size=3, padding=1)
        )
        self.qpe_head = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.ReLU()
        )

    def warp(self, img: torch.Tensor, flow: torch.Tensor):
        B, C, H, W = img.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, H, device=img.device),
            torch.linspace(-1, 1, W, device=img.device),
            indexing="ij"
        )
        grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).repeat(B, 1, 1, 1)
        flow_norm = flow.permute(0, 2, 3, 1) / torch.tensor([W / 2.0, H / 2.0], device=img.device)
        warped_grid = grid - flow_norm
        return F.grid_sample(img, warped_grid, mode="bilinear", padding_mode="border", align_corners=True)

    def forward(self, radar_history: torch.Tensor, forecast_steps: int = 12):
        B, T_in, C, H, W = radar_history.shape
        f_prev = radar_history[:, -2]
        f_curr = radar_history[:, -1]

        v_field = self.evolution_net(torch.cat([f_prev, f_curr], dim=1))

        radar_preds = []
        precip_preds = []
        current = f_curr

        for _ in range(forecast_steps):
            advected = self.warp(current, v_field)
            gen_in = torch.cat([advected, v_field], dim=1)
            residual = self.gen_blocks(gen_in)
            current = advected + residual
            radar_preds.append(current)
            qpe = self.qpe_head(current).squeeze(1)
            precip_preds.append(qpe)

        radar_forecast = torch.stack(radar_preds, dim=1)
        precip_forecast = torch.stack(precip_preds, dim=1)
        return radar_forecast, precip_forecast


# ==============================================================================
# 4. UNET3D
# ==============================================================================
class DoubleConv3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8 if out_channels >= 8 else 1, out_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8 if out_channels >= 8 else 1, out_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor):
        return self.conv(x)


class UNet3DForecaster(nn.Module):
    """3-D Spatio-Temporal U-Net transition model."""

    def __init__(
        self,
        radar_channels: int = 3,
        atm_channels: int = 72,
        base_channels: int = 16,
        out_channels: int = 3,
        forecast_steps: int = 12,
    ):
        super().__init__()
        self.forecast_steps = forecast_steps
        self.atm_encoder = nn.Sequential(
            nn.Conv2d(atm_channels, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, radar_channels, kernel_size=1),
        )
        self.enc1 = DoubleConv3D(radar_channels, base_channels)
        self.enc2 = DoubleConv3D(base_channels, base_channels * 2)
        self.pool = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.bottleneck = DoubleConv3D(base_channels * 2, base_channels * 4)
        self.up2 = nn.ConvTranspose3d(base_channels * 4, base_channels * 2, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.dec2 = DoubleConv3D(base_channels * 4, base_channels * 2)
        self.out_conv = nn.Conv3d(base_channels * 2, out_channels, kernel_size=1)
        self.qpe_head = nn.Sequential(
            nn.Conv2d(out_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.ReLU(),
        )

    def forward(self, radar_in: torch.Tensor, atm_ctx: torch.Tensor, num_steps: int = None):
        if num_steps is None:
            num_steps = self.forecast_steps
        B, T_in, C_rad, H, W = radar_in.shape
        x_3d = radar_in.permute(0, 2, 1, 3, 4)

        e1 = self.enc1(x_3d)
        p1 = self.pool(e1)
        e2 = self.enc2(p1)
        p2 = self.pool(e2)

        bn = self.bottleneck(p2)
        d2 = self.up2(bn)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        out_3d = self.out_conv(d2)
        delta_pool = out_3d.mean(dim=2)

        radar_forecasts = []
        precip_forecasts = []
        current_radar = radar_in[:, -1].clone()

        for step in range(num_steps):
            current_radar = current_radar + delta_pool
            radar_forecasts.append(current_radar)
            qpe = self.qpe_head(current_radar).squeeze(1)
            precip_forecasts.append(qpe)

        radar_tensor = torch.stack(radar_forecasts, dim=1)
        precip_tensor = torch.stack(precip_forecasts, dim=1)
        return radar_tensor, precip_tensor, delta_pool


UNet3D = UNet3DForecaster

__all__ = ["DiffCast", "Earthformer", "NowcastNet", "UNet3D", "UNet3DForecaster"]
