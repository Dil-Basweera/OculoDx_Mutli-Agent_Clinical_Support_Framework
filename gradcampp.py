import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image


class SwinV2GradCAMpp:
    """
    GradCAM++ for SwinV2-Tiny.

    Target layer: model.layers[-1].blocks[-1].norm2
    Output shape: (B, 64, 768) — 64 spatial tokens, 768 channels.
    The 64 tokens are reshaped to 8x8 for the heatmap.
    """

    def __init__(self, model):
        self.model       = model
        self.feature_map = None
        self._hook       = None

    def _register_hook(self):
        target = self.model.layers[-1].blocks[-1].norm2

        def _fwd(module, inp, out):
            self.feature_map = out   # (B, 64, 768)

        self._hook = target.register_forward_hook(_fwd)

    def remove_hooks(self):
        if self._hook:
            self._hook.remove()
            self._hook = None

    def generate(self, img_tensor: torch.Tensor, class_idx: int = None):
        """
        Returns:
            cam_2d    — (H, W) float32 numpy array normalised [0, 1]
            class_idx — predicted (or forced) class index
            probs     — (num_classes,) softmax probabilities
        """
        self.model.eval()

        with torch.enable_grad():
            img_tensor = img_tensor.clone().requires_grad_(True)
            self._register_hook()

            logits = self.model(img_tensor)
            self.feature_map.retain_grad()

            probs = F.softmax(logits[0], dim=0).detach().cpu().numpy()
            if class_idx is None:
                class_idx = int(logits.argmax(dim=1).item())

            self.model.zero_grad()
            score = logits[0, class_idx]
            score.backward()

        grads = self.feature_map.grad   # (B, 64, 768)
        acts  = self.feature_map.detach()

        # GradCAM++ weights
        # alpha_ij = grads^2 / (2*grads^2 + sum(acts * grads^3) + eps)
        # weights  = sum_ij(alpha_ij * ReLU(grads_ij))
        # (All operations over the channel dim=2)

        grads_ = grads[0]    # (64, 768)
        acts_  = acts[0]     # (64, 768)

        grads2 = grads_ ** 2
        grads3 = grads_ ** 3

        # sum(acts * grads^3) over spatial (dim=0, tokens)
        denom = 2.0 * grads2 + (acts_ * grads3).sum(dim=0, keepdim=True)
        denom = denom.clamp(min=1e-8)

        alpha  = grads2 / denom                          # (64, 768)
        weights = (alpha * F.relu(grads_)).sum(dim=-1)   # (64,)  — over channels

        # Reshape to 8x8 
        cam = weights.reshape(8, 8).cpu().numpy()
        cam = np.maximum(cam, 0)   # ReLU

        lo, hi = cam.min(), cam.max()
        if hi - lo > 1e-8:
            cam = (cam - lo) / (hi - lo)

        return cam, class_idx, probs


def generate_gradcampp_overlay(model, img_tensor, original_img_path,
                                output_path, class_idx=None, alpha=0.45):
    """
    Generate GradCAM++ heatmap + 3-panel overlay image.
    Same return signature as generate_attention_overlay for drop-in use.

    Returns:
        output_path      — path to saved 3-panel PNG
        overlay_only_path — overlay-only PNG
        cam_2d           — (H, W) normalised numpy array
        probs            — (num_classes,) softmax probabilities
    """
    os.makedirs(
        os.path.dirname(output_path) if os.path.dirname(output_path) else ".",
        exist_ok=True,
    )

    gc = SwinV2GradCAMpp(model)
    try:
        cam_2d, _, probs = gc.generate(img_tensor, class_idx)
    finally:
        gc.remove_hooks()

    cam_pil  = Image.fromarray((cam_2d * 255).astype(np.uint8))
    cam_256  = np.array(cam_pil.resize((256, 256), Image.BILINEAR)) / 255.0

    orig     = Image.open(original_img_path).convert('RGB').resize((256, 256))
    orig_arr = np.array(orig) / 255.0

    heatmap_rgb = plt.cm.jet(cam_256)[:, :, :3]
    overlay     = np.clip((1 - alpha) * orig_arr + alpha * heatmap_rgb, 0, 1)

    BG  = '#0f172a'
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.patch.set_facecolor(BG)

    panels = [
        (orig_arr, 'Original OCT Scan',  None),
        (cam_256,  'GradCAM++ Attention', 'jet'),
        (overlay,  'Overlay',            None),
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

    plt.suptitle('Explainability Analysis (GradCAM++)',
                 color='white', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout(pad=2.0)
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close()

    overlay_only_path = output_path.replace('.png', '_overlay_only.png')
    plt.imsave(overlay_only_path, overlay)

    return output_path, overlay_only_path, cam_2d, probs