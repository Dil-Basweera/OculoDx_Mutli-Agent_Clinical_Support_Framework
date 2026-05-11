import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image


class SwinV2AttentionRollout:
    """
    Fixed Attention Rollout for SwinV2-Tiny.

    Key design choices:
    - Hooks capture post-softmax attention weights at attn_drop in every block.
    - Blocks are grouped by their num_windows dimension (stage proxy).
    - Within each stage, proper matrix rollout is computed:
        R_stage = A_block_last @ ... @ A_block_first
    - The final heatmap combines all stages via weighted spatial average,
      giving more weight to the last stage (most classification-relevant).
    - discard_ratio=0.5 (was 0.9) keeps enough signal for visible localisation.
    """

    def __init__(self, model, discard_ratio: float = 0.5):
        self.model        = model
        self.discard_ratio = discard_ratio
        self._attn_maps   = []   # list of (B*num_windows, heads, wL, wL)
        self._hooks       = []

    # ── Hook management ──

    def _register_hooks(self):
        self._attn_maps = []
        self._hooks     = []
        for layer in self.model.layers:
            for block in layer.blocks:
                if hasattr(block, 'attn') and hasattr(block.attn, 'attn_drop'):
                    h = block.attn.attn_drop.register_forward_hook(self._make_hook())
                    self._hooks.append(h)

    def _make_hook(self):
        def fn(module, inp, out):
            # inp[0]: (B*num_windows, heads, wL, wL) — post-softmax attention
            self._attn_maps.append(inp[0].detach().cpu())
        return fn

    def _remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    # ── Core rollout ───

    def _process_block(self, attn: torch.Tensor) -> torch.Tensor:
        """
        Process one block's attention maps into a normalised (B*W, wL, wL) matrix.

        Steps:
          1. Average over attention heads → (B*W, wL, wL)
          2. Zero the lowest discard_ratio fraction of weights per window (noise removal)
          3. Add identity matrix (models residual/skip connections)
          4. Row-normalise so each row sums to 1

        Returns: (B*W, wL, wL) normalised attention matrix
        """
        a = attn.mean(dim=1)   # avg over heads → (B*W, wL, wL)

        # Discard lowest attention weights
        flat      = a.reshape(a.shape[0], -1)
        threshold = flat.quantile(self.discard_ratio, dim=-1,
                                  keepdim=True).unsqueeze(-1)
        a = torch.where(a >= threshold, a, torch.zeros_like(a))

        # Add identity (residual modelling), normalise rows
        I = torch.eye(a.shape[-1]).unsqueeze(0)
        a = (a + I) / 2.0
        a = a / a.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        return a   # (B*W, wL, wL)

    def _rollout(self) -> np.ndarray:
        """
        Compute the attention rollout heatmap.

        Strategy:
          - Group blocks by num_windows (stage proxy for spatial resolution).
          - Within each stage: compute proper matrix rollout
              R = A_last @ ... @ A_first  (matrix multiplication, NOT element-wise)
          - Extract per-stage token importance: mean of rollout columns (mean attention
            received by each token across all query tokens).
          - Reconstruct a 2D spatial map for each stage.
          - Combine stages: weighted average (later stages get higher weight since
            they are closer to the classification head).

        Returns: (H, W) float32 numpy array, normalised [0, 1].
        """
        if not self._attn_maps:
            return np.zeros((8, 8), dtype=np.float32)

        # ── Group blocks by num_windows (= B * num_windows_in_stage) ─
        # For SwinV2-Tiny with input 256x256 and window 8x8:
        #   Stage 0: feature 64x64 → 64 windows → B*64 = 64
        #   Stage 1: feature 32x32 → 16 windows → B*16 = 16
        #   Stage 2: feature 16x16 →  4 windows → B*4  = 4
        #   Stage 3: feature 8x8   →  1 window  → B*1  = 1
        groups: dict[int, list[torch.Tensor]] = {}
        for attn in self._attn_maps:
            nw = attn.shape[0]  # B * num_windows
            if nw not in groups:
                groups[nw] = []
            groups[nw].append(self._process_block(attn))

        # ── Per-stage matrix rollout
        stage_results = []   # list of (num_windows, wL) token importance vectors

        # Sort stages by num_windows descending (early→late stages: 64,16,4,1)
        for nw in sorted(groups.keys(), reverse=True):
            block_list = groups[nw]   # list of (nw, wL, wL) tensors

            # Initialise rollout as identity for each window
            wL      = block_list[0].shape[-1]
            rollout = torch.eye(wL).unsqueeze(0).expand(nw, -1, -1).clone()

            # Proper matrix rollout: R = A_last @ ... @ A_first
            # (blocks are stored in forward order, so we iterate forward)
            for A in block_list:
                rollout = torch.bmm(A, rollout)   # (nw, wL, wL)

            # Token importance: mean attention received by each token
            # = column mean of the rollout matrix
            token_imp = rollout.mean(dim=-2)    # (nw, wL) — mean over query dim
            stage_results.append((nw, wL, token_imp))

        if not stage_results:
            return np.zeros((8, 8), dtype=np.float32)

        # Reconstruct 2D spatial maps and combine
        # We always upsample/downsample everything to the last-stage resolution
        # (8x8 for SwinV2-Tiny 256), then take a weighted average.

        # Target: last stage (smallest nw = 1 window → 8x8 spatial grid)
        # For each stage, reconstruct global spatial map:
        #   - Within each window, token_imp gives (wL,) → reshape to (wH, wW)
        #   - Tile windows back to global spatial map

        combined_maps = []
        weights       = []

        # Sorted in stage order (early first)
        for stage_idx, (nw, wL, token_imp) in enumerate(stage_results):
            wH = wW = int(round(wL ** 0.5))
            if wH * wW != wL:
                wH = int(wL ** 0.5) + 1
                wW = wH

            # Per-window importance maps: (nw, wH, wW)
            per_window = token_imp.numpy().reshape(nw, wH, wW)

            # Reconstruct global map by tiling windows spatially
            # Number of windows along H and W:
            num_w_total = nw  # B is 1
            n_tiles = int(round(num_w_total ** 0.5))
            if n_tiles * n_tiles < num_w_total:
                n_tiles += 1

            # Pad to n_tiles x n_tiles if needed
            pad = n_tiles * n_tiles - num_w_total
            if pad > 0:
                padding = np.zeros((pad, wH, wW))
                per_window = np.concatenate([per_window, padding], axis=0)

            # Tile into global map: (n_tiles*wH, n_tiles*wW)
            rows = []
            for r in range(n_tiles):
                row_windows = per_window[r * n_tiles: (r + 1) * n_tiles]  # (n_tiles, wH, wW)
                rows.append(np.concatenate(row_windows, axis=1))           # (wH, n_tiles*wW)
            global_map = np.concatenate(rows, axis=0)                      # (n_tiles*wH, n_tiles*wW)

            # Normalise this stage's map to [0,1]
            lo, hi = global_map.min(), global_map.max()
            if hi - lo > 1e-8:
                global_map = (global_map - lo) / (hi - lo)

            # Upsample/downsample to 8x8 (last stage resolution)
            target_h = target_w = 8
            resized = np.array(
                Image.fromarray((global_map * 255).astype(np.uint8))
                     .resize((target_w, target_h), Image.BILINEAR)
            ) / 255.0

            combined_maps.append(resized)
            # Later stages (smaller nw) are closer to classification head → higher weight
            stage_weight = 1.0 / (stage_idx + 1)  # 1, 0.5, 0.33, 0.25 for 4 stages
            weights.append(stage_weight)

        # Weighted average across stages
        weights_arr = np.array(weights)
        weights_arr = weights_arr / weights_arr.sum()

        heatmap = np.zeros((8, 8), dtype=np.float32)
        for w, m in zip(weights_arr, combined_maps):
            heatmap += w * m.astype(np.float32)

        # Final normalisation
        lo, hi = heatmap.min(), heatmap.max()
        if hi - lo > 1e-8:
            heatmap = (heatmap - lo) / (hi - lo)

        return heatmap

    # Public API

    def generate(self, img_tensor: torch.Tensor):
        """
        Returns:
            cam_2d — (H, W) float32 numpy array normalised [0, 1]
            probs  — (num_classes,) numpy array of softmax probabilities
        """
        self.model.eval()
        self._register_hooks()
        self._attn_maps = []

        with torch.no_grad():
            logits = self.model(img_tensor)
            probs  = F.softmax(logits[0], dim=0).cpu().numpy()

        self._remove_hooks()
        cam_2d = self._rollout()
        return cam_2d, probs


# Shared instance 

_rollout_obj = None

def _get_rollout(model):
    global _rollout_obj
    if _rollout_obj is None:
        _rollout_obj = SwinV2AttentionRollout(model, discard_ratio=0.5)
    return _rollout_obj


#  3-panel overlay generator

def generate_attention_overlay(model, img_tensor, original_img_path,
                                output_path, alpha: float = 0.45):
    """
    Generate Attention Rollout heatmap + 3-panel overlay image.

    Returns:
        output_path — path to saved 3-panel PNG
        _           — overlay-only path (kept for API compatibility)
        raw_cam     — (H, W) normalised numpy array
        probs       — (num_classes,) softmax probabilities
    """
    os.makedirs(
        os.path.dirname(output_path) if os.path.dirname(output_path) else ".",
        exist_ok=True,
    )

    rollout_obj  = _get_rollout(model)
    cam_2d, probs = rollout_obj.generate(img_tensor)

    # Upsample to 256x256
    cam_pil  = Image.fromarray((cam_2d * 255).astype(np.uint8))
    cam_256  = np.array(cam_pil.resize((256, 256), Image.BILINEAR)) / 255.0

    orig     = Image.open(original_img_path).convert('RGB').resize((256, 256))
    orig_arr = np.array(orig) / 255.0

    heatmap_rgb = plt.cm.jet(cam_256)[:, :, :3]
    overlay     = np.clip((1 - alpha) * orig_arr + alpha * heatmap_rgb, 0, 1)

    # 3-panel figure
    BG  = '#0f172a'
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.patch.set_facecolor(BG)

    panels = [
        (orig_arr, 'Original OCT Scan',     None),
        (cam_256,  'Attention Rollout Map',  'jet'),
        (overlay,  'Overlay',               None),
    ]
    for ax, (data, title, cmap) in zip(axes, panels):
        ax.set_facecolor(BG)
        ax.imshow(data, cmap=cmap, vmin=0, vmax=1) if cmap else ax.imshow(data)
        ax.set_title(title, color='white', fontsize=12, fontweight='bold', pad=10)
        ax.axis('off')

    sm   = plt.cm.ScalarMappable(cmap='jet', norm=plt.Normalize(0, 1))
    cbar = plt.colorbar(sm, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white', fontsize=8)
    cbar.set_label('Attention Intensity', color='white', fontsize=9)

    plt.suptitle('Explainability Analysis (Attention Rollout)',
                 color='white', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout(pad=2.0)
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close()

    overlay_only_path = output_path.replace('.png', '_overlay_only.png')
    plt.imsave(overlay_only_path, overlay)

    return output_path, overlay_only_path, cam_2d, probs