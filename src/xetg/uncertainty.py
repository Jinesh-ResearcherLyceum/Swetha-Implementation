r"""Regularized Hybrid Deng Entropy (RHDE) Uncertainty Descriptors (Section 4.2.2).

Computes the patch uncertainty descriptor u_{c, p} for every spatial patch p and
radar channel c (Z_H, Z_DR, K_DP) from the absolute changes of the patch-mean
value over the three most recent frame intervals:
  \Delta_{c, p} = {\delta_1, \delta_2, \delta_3}

For every non-empty subset A \subseteq \Delta_{c, p}:
  m(A) = \frac{\exp(-H_S(A))}{\sum_{B \subseteq \Delta_{c, p}, B \ne \emptyset} \exp(-H_S(B))}
  w_d(A) = \frac{1}{1 + \sigma^2(A)}
  u_{c, p} = \sum_{A \subseteq \Delta_{c, p}, A \ne \emptyset} m(A) \cdot w_d(A) \cdot \ln(2^{|A|} - 1)  (Eqs. 13-14)

The three RHDE maps are upsampled to the grid and appended to the normalized state.
"""

import itertools
import numpy as np

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


def compute_subset_shannon_entropy(values: np.ndarray) -> float:
    """Computes normalized Shannon entropy H_S(A) for a subset of values.

    Divided by ln(|A|) and set to zero for single-element subsets.
    """
    k = len(values)
    if k <= 1:
        return 0.0

    total = np.sum(values)
    if total <= 1e-12:
        return 0.0

    p = values / total
    p = p[p > 1e-12]
    h = -np.sum(p * np.log(p))
    norm_h = h / np.log(k)
    return float(norm_h)


def compute_rhde_scalar(deltas: np.ndarray) -> float:
    r"""Computes RHDE uncertainty descriptor for 3 temporal absolute changes (Eqs. 13-14).

    Args:
        deltas: 1D array of length 3 containing {\delta_1, \delta_2, \delta_3}
    Returns:
        u: scalar uncertainty value
    """
    items = list(deltas)
    subsets = []
    # All non-empty subsets of length 1, 2, 3 (2^3 - 1 = 7 subsets)
    for r in range(1, len(items) + 1):
        for sub in itertools.combinations(items, r):
            subsets.append(np.array(sub, dtype=np.float32))

    # Compute unnormalized belief masses exp(-H_S(A)) and dispersion weights w_d(A)
    exp_neg_h = []
    w_d_list = []
    cardinality_factor = []

    for sub in subsets:
        card = len(sub)
        h_s = compute_subset_shannon_entropy(sub)
        exp_neg_h.append(np.exp(-h_s))

        var_a = float(np.var(sub)) if card > 1 else 0.0
        w_d = 1.0 / (1.0 + var_a)
        w_d_list.append(w_d)

        # ln(2^{|A|} - 1), zero for |A|=1 since ln(2^1 - 1) = ln(1) = 0
        if card == 1:
            cardinality_factor.append(0.0)
        else:
            cardinality_factor.append(np.log(2**card - 1.0))

    exp_neg_h = np.array(exp_neg_h, dtype=np.float32)
    sum_exp = np.sum(exp_neg_h) + 1e-12
    belief_masses = exp_neg_h / sum_exp  # m(A)

    w_d_arr = np.array(w_d_list, dtype=np.float32)
    card_arr = np.array(cardinality_factor, dtype=np.float32)

    # Eq. (14): sum_A m(A) * w_d(A) * ln(2^{|A|} - 1)
    u = float(np.sum(belief_masses * w_d_arr * card_arr))
    return max(0.0, u)


class PatchUncertaintyDescriptor:

    """Computes RHDE patch uncertainty maps across radar history frames.

    Extracts non-overlapping or strided patches of size (P, P), computes
    RHDE per patch and channel, and upsamples back to full spatial grid (H, W).
    """

    def __init__(self, patch_size: int = 16, num_recent_frames: int = 4):
        self.patch_size = patch_size
        self.num_intervals = 3  # 3 recent intervals -> 4 recent frames

    def compute_patch_rhde_maps(
        self,
        radar_history: np.ndarray,
    ) -> np.ndarray:
        """Computes RHDE maps for each radar channel.

        Args:
            radar_history: (T, C, H, W) or (C, T, H, W), where T >= 4.
        Returns:
            rhde_grid: (C, H, W) upsampled RHDE uncertainty maps.
        """
        if radar_history.ndim == 4 and radar_history.shape[0] < radar_history.shape[1]:
            # (T, C, H, W)
            t_len, c_len, h, w = radar_history.shape
            frames = radar_history[-4:]  # Last 4 frames -> 3 intervals
            # Shape: (4, C, H, W) -> transpose to (C, 4, H, W)
            frames = np.transpose(frames, (1, 0, 2, 3))
        elif radar_history.ndim == 4 and radar_history.shape[1] < radar_history.shape[0]:
            # (C, T, H, W)
            c_len, t_len, h, w = radar_history.shape
            frames = radar_history[:, -4:]
        else:
            raise ValueError(f"Unexpected radar_history shape {radar_history.shape}")

        p = self.patch_size
        num_patches_y = h // p
        num_patches_x = w // p

        rhde_patches = np.zeros((c_len, num_patches_y, num_patches_x), dtype=np.float32)

        for c in range(c_len):
            for py in range(num_patches_y):
                y0, y1 = py * p, (py + 1) * p
                for px in range(num_patches_x):
                    x0, x1 = px * p, (px + 1) * p
                    patch_frames = frames[c, :, y0:y1, x0:x1]  # (4, P, P)
                    patch_means = np.mean(patch_frames, axis=(1, 2))  # (4,)
                    # Absolute changes over the 3 intervals
                    deltas = np.abs(np.diff(patch_means))  # (3,)
                    rhde_patches[c, py, px] = compute_rhde_scalar(deltas)

        # Upsample patch grid to (C, H, W)
        if HAS_TORCH:
            tensor_patches = torch.from_numpy(rhde_patches).unsqueeze(0)  # (1, C, Py, Px)
            upsampled = F.interpolate(tensor_patches, size=(h, w), mode="bilinear", align_corners=False)
            return upsampled.squeeze(0).cpu().numpy()
        else:
            # Repeat elements to match grid
            rhde_grid = np.repeat(np.repeat(rhde_patches, p, axis=1), p, axis=2)
            return rhde_grid[:c_len, :h, :w]

    def forward_torch(self, radar_history: "torch.Tensor") -> "torch.Tensor":
        """PyTorch-compatible wrapper for batch processing."""
        # radar_history: (B, T, C, H, W)
        batch_size, t, c, h, w = radar_history.shape
        np_hist = radar_history.detach().cpu().numpy()
        batch_outputs = []
        for b in range(batch_size):
            rhde_b = self.compute_patch_rhde_maps(np_hist[b])
            batch_outputs.append(rhde_b)
        out_tensor = torch.from_numpy(np.stack(batch_outputs, axis=0)).to(
            device=radar_history.device, dtype=radar_history.dtype
        )
        return out_tensor


RHDEUncertaintyDescriptor = PatchUncertaintyDescriptor
__all__ = ["PatchUncertaintyDescriptor", "RHDEUncertaintyDescriptor"]

