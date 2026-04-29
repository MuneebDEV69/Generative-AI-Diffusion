import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import math
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
import io
import time

# ───────────────────────────────────────────────
# PAGE CONFIG
# ───────────────────────────────────────────────
st.set_page_config(
    page_title="DDPM Face Generator",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .block-container { padding-top: 1.5rem; }
    .metric-box {
        background: #1e2130;
        border-radius: 10px;
        padding: 12px 18px;
        text-align: center;
        border: 1px solid #2e3250;
    }
    .metric-box h3 { color: #7c83fd; font-size: 1.6rem; margin: 0; }
    .metric-box p  { color: #aaa; font-size: 0.8rem; margin: 0; }
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #7c83fd, #a78bfa);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1rem;
        font-weight: 600;
        font-size: 1rem;
    }
    .stButton > button:hover { opacity: 0.88; }
    h1, h2, h3 { color: #e2e8f0; }
    .caption-text { color: #888; font-size: 0.78rem; text-align: center; }
</style>
""", unsafe_allow_html=True)


# ───────────────────────────────────────────────
# DEVICE
# ───────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ───────────────────────────────────────────────
# DIFFUSION SCHEDULE  (keep in sync with training)
# ───────────────────────────────────────────────
T          = 1000
IMG_SIZE   = 64
BETA_START = 1e-4
BETA_END   = 0.02

betas               = torch.linspace(BETA_START, BETA_END, T)
alphas              = 1.0 - betas
alpha_hat           = torch.cumprod(alphas, dim=0)
sqrt_alpha_hat      = torch.sqrt(alpha_hat)
sqrt_one_minus_ah   = torch.sqrt(1.0 - alpha_hat)
sqrt_recip_alpha    = torch.sqrt(1.0 / alphas)
beta_hat            = betas * (1.0 - torch.cat([torch.tensor([0.0]), alpha_hat[:-1]])) \
                      / (1.0 - alpha_hat)   # posterior variance


def get_index(vals, t, x_shape):
    """Index schedule tensors by timestep. All ops stay on same device."""
    batch_size = t.shape[0]
    out = vals.to(t.device).gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))


def forward_diffusion(x0, t):
    noise = torch.randn_like(x0)
    sqrt_ah_t   = get_index(sqrt_alpha_hat, t, x0.shape)
    sqrt_omah_t = get_index(sqrt_one_minus_ah, t, x0.shape)
    xt = sqrt_ah_t * x0 + sqrt_omah_t * noise
    return xt, noise


# ───────────────────────────────────────────────
# U-NET  (identical to Cell 7)
# ───────────────────────────────────────────────
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device   = t.device
        half_dim = self.dim // 2
        emb      = math.log(10000) / (half_dim - 1)
        emb      = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb      = t[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.time_mlp  = nn.Linear(time_dim, out_ch)
        self.conv1     = nn.Conv2d(in_ch,  out_ch, 3, padding=1)
        self.conv2     = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm1     = nn.GroupNorm(8, out_ch)
        self.norm2     = nn.GroupNorm(8, out_ch)
        self.act       = nn.SiLU()
        self.skip      = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t):
        h = self.act(self.norm1(self.conv1(x)))
        h = h + self.time_mlp(t)[:, :, None, None]
        h = self.act(self.norm2(self.conv2(h)))
        return h + self.skip(x)


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 4, 2, 1)
    def forward(self, x): return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.ConvTranspose2d(ch, ch, 4, 2, 1)
    def forward(self, x): return self.conv(x)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        td = 256
        self.time_mlp    = nn.Sequential(SinusoidalPositionEmbeddings(td), nn.Linear(td, td), nn.SiLU())
        self.conv0       = nn.Conv2d(3, 64, 3, padding=1)
        self.down1       = ResidualBlock(64,  128, td)
        self.downsample1 = Downsample(128)
        self.down2       = ResidualBlock(128, 256, td)
        self.downsample2 = Downsample(256)
        self.bottleneck  = ResidualBlock(256, 256, td)
        self.upsample1   = Upsample(256)
        self.up1         = ResidualBlock(256, 128, td)
        self.upsample2   = Upsample(128)
        self.up2         = ResidualBlock(128,  64, td)
        self.final       = nn.Conv2d(64, 3, 1)

    def forward(self, x, t):
        t  = self.time_mlp(t)
        x1 = self.conv0(x)
        x2 = self.down1(x1, t);  x3 = self.downsample1(x2)
        x4 = self.down2(x3, t);  x5 = self.downsample2(x4)
        x6 = self.bottleneck(x5, t)
        x  = self.up1(self.upsample1(x6), t)
        x  = self.up2(self.upsample2(x),  t)
        return self.final(x)


# ───────────────────────────────────────────────
# SAMPLING  (DDPM reverse process)
# ───────────────────────────────────────────────
@torch.no_grad()
def sample_ddpm(model, n_images=4, capture_steps=None):
    """Full DDPM reverse diffusion. Returns final images + intermediate frames."""
    model.eval()
    x = torch.randn(n_images, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)
    intermediates = {}

    for t_val in reversed(range(T)):
        t_tensor = torch.full((n_images,), t_val, device=DEVICE, dtype=torch.long)
        pred_noise = model(x, t_tensor)

        beta_t          = get_index(betas,            t_tensor, x.shape)
        sqrt_omah_t     = get_index(sqrt_one_minus_ah, t_tensor, x.shape)
        sqrt_recip_a_t  = get_index(sqrt_recip_alpha,  t_tensor, x.shape)

        mean = sqrt_recip_a_t * (x - beta_t / sqrt_omah_t * pred_noise)

        if t_val > 0:
            noise = torch.randn_like(x)
            var   = get_index(beta_hat, t_tensor, x.shape)
            x     = mean + torch.sqrt(var) * noise
        else:
            x = mean

        if capture_steps and t_val in capture_steps:
            intermediates[t_val] = x.clone()

    return x, intermediates


@torch.no_grad()
def sample_ddim(model, n_images=4, ddim_steps=50):
    """Faster DDIM sampling (subset of timesteps)."""
    model.eval()
    step_size  = T // ddim_steps
    timesteps  = list(reversed(range(0, T, step_size)))
    x          = torch.randn(n_images, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)

    for i, t_val in enumerate(timesteps):
        t_tensor   = torch.full((n_images,), t_val, device=DEVICE, dtype=torch.long)
        pred_noise = model(x, t_tensor)

        ah_t   = get_index(alpha_hat, t_tensor, x.shape)
        pred_x0 = (x - torch.sqrt(1 - ah_t) * pred_noise) / torch.sqrt(ah_t)
        pred_x0 = pred_x0.clamp(-1, 1)

        if i + 1 < len(timesteps):
            t_prev     = timesteps[i + 1]
            t_prev_ten = torch.full((n_images,), t_prev, device=DEVICE, dtype=torch.long)
            ah_prev    = get_index(alpha_hat, t_prev_ten, x.shape)
            x = torch.sqrt(ah_prev) * pred_x0 + torch.sqrt(1 - ah_prev) * pred_noise
        else:
            x = pred_x0

    return x


def tensor_to_pil(t):
    img = (t.clamp(-1, 1) + 1) / 2
    img = (img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(img)


def grid_figure(tensors, cols=4, title=""):
    n    = len(tensors)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    fig.patch.set_facecolor("#0e1117")
    axes = np.array(axes).flatten()
    for i, t in enumerate(tensors):
        img = (t.clamp(-1, 1) + 1) / 2
        img = img.permute(1, 2, 0).cpu().numpy()
        axes[i].imshow(img)
        axes[i].axis("off")
    for j in range(n, len(axes)):
        axes[j].axis("off")
    if title:
        fig.suptitle(title, color="white", fontsize=13)
    plt.tight_layout()
    return fig


def fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    return buf


# ───────────────────────────────────────────────
# MODEL LOADER
# ───────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model(ckpt_path):
    model = UNet().to(DEVICE)
    ckpt  = torch.load(ckpt_path, map_location=DEVICE)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state)
    model.eval()
    return model


# ───────────────────────────────────────────────
# SIDEBAR
# ───────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Controls")
    st.markdown("---")

    ckpt_file = st.file_uploader("Upload model checkpoint (.pt / .pth)", type=["pt", "pth"])

    st.markdown("### Sampling")
    sampler      = st.radio("Sampler", ["DDPM (full)", "DDIM (fast)"], index=1)
    n_images     = st.slider("Number of images", 1, 16, 4)
    ddim_steps   = st.slider("DDIM steps (only for DDIM)", 10, 200, 50, step=10)
    seed         = st.number_input("Seed (-1 = random)", value=-1, step=1)

    st.markdown("### Forward Diffusion")
    upload_img   = st.file_uploader("Upload image for noising demo", type=["png", "jpg", "jpeg"])
    noise_steps  = st.slider("Noise steps to show", 3, 10, 6)

    st.markdown("---")
    st.markdown(f"""
    <div class='metric-box'><h3>{str(DEVICE).upper()}</h3><p>Active device</p></div>
    """, unsafe_allow_html=True)
    st.markdown(f"""
    <div class='metric-box' style='margin-top:8px'><h3>{T}</h3><p>Diffusion timesteps (T)</p></div>
    """, unsafe_allow_html=True)
    st.markdown(f"""
    <div class='metric-box' style='margin-top:8px'><h3>{IMG_SIZE}×{IMG_SIZE}</h3><p>Output resolution</p></div>
    """, unsafe_allow_html=True)


# ───────────────────────────────────────────────
# MAIN AREA
# ───────────────────────────────────────────────
st.title("🎨 DDPM Face Generator — CelebA-HQ")
st.caption("Denoising Diffusion Probabilistic Model · UNet backbone · Forward & Reverse diffusion explorer")

tab1, tab2, tab3, tab4 = st.tabs([
    "🖼️ Generate Faces",
    "📉 Forward Diffusion",
    "📊 Schedule Inspector",
    "ℹ️ Model Info",
])


# ══════════════════════════════════════════════
# TAB 1 — GENERATE
# ══════════════════════════════════════════════
with tab1:
    st.subheader("Generate New Faces")

    model = None
    if ckpt_file is not None:
        ckpt_bytes = ckpt_file.read()
        ckpt_buf   = io.BytesIO(ckpt_bytes)
        with st.spinner("Loading checkpoint…"):
            try:
                unet  = UNet().to(DEVICE)
                ckpt  = torch.load(ckpt_buf, map_location=DEVICE)
                state = ckpt.get("model_state_dict", ckpt)
                unet.load_state_dict(state)
                unet.eval()
                model = unet
                st.success(f"Checkpoint loaded  ·  {sum(p.numel() for p in unet.parameters()):,} parameters")
            except Exception as e:
                st.error(f"Failed to load checkpoint: {e}")
    else:
        st.info("Upload a `.pt` checkpoint in the sidebar to enable generation.  \n"
                "Until then, a random (untrained) model is used for demonstration.")
        model = UNet().to(DEVICE)

    generate_btn = st.button("🚀 Generate Images", key="gen")

    if generate_btn:
        if seed != -1:
            torch.manual_seed(int(seed))
            np.random.seed(int(seed))

        with st.spinner("Running reverse diffusion…"):
            t0 = time.time()
            if sampler == "DDPM (full)":
                capture = list(range(0, T, T // 6))
                imgs, intermediates = sample_ddpm(model, n_images=n_images, capture_steps=capture)
            else:
                imgs = sample_ddim(model, n_images=n_images, ddim_steps=ddim_steps)
                intermediates = {}
            elapsed = time.time() - t0

        st.success(f"Done in {elapsed:.1f}s")

        # Show grid
        fig = grid_figure(list(imgs), cols=min(4, n_images), title="Generated Faces")
        st.pyplot(fig, use_container_width=True)
        st.download_button("⬇️ Download grid", fig_to_bytes(fig), "generated.png", "image/png")

        # Denoising trajectory (DDPM only)
        if intermediates:
            st.markdown("#### Denoising Trajectory (first image)")
            steps_sorted = sorted(intermediates.keys(), reverse=True)
            traj = [intermediates[s][0] for s in steps_sorted]
            fig2 = grid_figure(traj, cols=len(traj), title="Noise → Image")
            st.pyplot(fig2, use_container_width=True)

        # Individual downloads
        st.markdown("#### Individual Images")
        cols = st.columns(min(4, n_images))
        for i, img_t in enumerate(imgs):
            pil = tensor_to_pil(img_t)
            buf = io.BytesIO(); pil.save(buf, "PNG"); buf.seek(0)
            with cols[i % 4]:
                st.image(pil, use_container_width=True)
                st.download_button(f"⬇️ img_{i+1}.png", buf, f"img_{i+1}.png", "image/png", key=f"dl_{i}")


# ══════════════════════════════════════════════
# TAB 2 — FORWARD DIFFUSION
# ══════════════════════════════════════════════
with tab2:
    st.subheader("Forward Diffusion Explorer")
    st.caption("Watch a real image get progressively destroyed by noise across timesteps.")

    if upload_img is not None:
        raw   = Image.open(upload_img).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        arr   = np.array(raw).astype(np.float32) / 127.5 - 1.0      # [-1, 1]
        x0    = torch.tensor(arr).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

        t_vals = torch.linspace(0, T - 1, noise_steps).long()
        fig, axes = plt.subplots(1, noise_steps + 1, figsize=((noise_steps + 1) * 2.8, 3))
        fig.patch.set_facecolor("#0e1117")

        # original
        orig_np = (x0[0].cpu().clamp(-1, 1) + 1) / 2
        axes[0].imshow(orig_np.permute(1, 2, 0).numpy())
        axes[0].set_title("t=0\n(original)", color="white", fontsize=9)
        axes[0].axis("off")

        for i, t_v in enumerate(t_vals):
            t_batch = t_v.unsqueeze(0).to(DEVICE)
            xt, _   = forward_diffusion(x0, t_batch)
            img_np  = (xt[0].cpu().clamp(-1, 1) + 1) / 2
            axes[i + 1].imshow(img_np.permute(1, 2, 0).numpy())
            axes[i + 1].set_title(f"t={t_v.item()}", color="white", fontsize=9)
            axes[i + 1].axis("off")

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)

        # SNR curve for this image
        st.markdown("#### Signal-to-Noise Ratio across timesteps")
        ts   = np.arange(T)
        snr  = alpha_hat.numpy() / (1 - alpha_hat.numpy() + 1e-8)
        fig3, ax = plt.subplots(figsize=(8, 3))
        fig3.patch.set_facecolor("#0e1117")
        ax.set_facecolor("#1e2130")
        ax.plot(ts, snr, color="#7c83fd", linewidth=1.8)
        ax.set_xlabel("Timestep t", color="white"); ax.set_ylabel("SNR", color="white")
        ax.set_title("Signal-to-Noise Ratio (log scale)", color="white")
        ax.set_yscale("log"); ax.tick_params(colors="white")
        for spine in ax.spines.values(): spine.set_edgecolor("#2e3250")
        plt.tight_layout()
        st.pyplot(fig3, use_container_width=True)
    else:
        st.info("Upload an image in the sidebar to use this tab.")


# ══════════════════════════════════════════════
# TAB 3 — SCHEDULE INSPECTOR
# ══════════════════════════════════════════════
with tab3:
    st.subheader("Noise Schedule Inspector")

    ts   = np.arange(T)
    fig4, axes4 = plt.subplots(2, 2, figsize=(12, 7))
    fig4.patch.set_facecolor("#0e1117")
    plots = [
        (betas.numpy(),            "Beta (β)",              "#f87171"),
        (alpha_hat.numpy(),        "Cumulative Alpha (ᾱ)",  "#7c83fd"),
        (sqrt_alpha_hat.numpy(),   "√ᾱ  (signal coeff)",   "#34d399"),
        (sqrt_one_minus_ah.numpy(),"√(1−ᾱ) (noise coeff)", "#fbbf24"),
    ]
    for ax, (vals, label, color) in zip(axes4.flatten(), plots):
        ax.set_facecolor("#1e2130")
        ax.plot(ts, vals, color=color, linewidth=1.8)
        ax.set_title(label, color="white", fontsize=10)
        ax.tick_params(colors="white")
        ax.set_xlabel("Timestep", color="#aaa", fontsize=8)
        for spine in ax.spines.values(): spine.set_edgecolor("#2e3250")
    plt.tight_layout()
    st.pyplot(fig4, use_container_width=True)

    # Table summary at key timesteps
    st.markdown("#### Key Timestep Values")
    key_ts = [0, 100, 250, 500, 750, 900, 999]
    rows   = []
    for t_v in key_ts:
        rows.append({
            "t":          t_v,
            "β_t":        f"{betas[t_v].item():.5f}",
            "ᾱ_t":        f"{alpha_hat[t_v].item():.5f}",
            "√ᾱ_t":       f"{sqrt_alpha_hat[t_v].item():.4f}",
            "√(1−ᾱ_t)":   f"{sqrt_one_minus_ah[t_v].item():.4f}",
        })
    import pandas as pd
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════
# TAB 4 — MODEL INFO
# ══════════════════════════════════════════════
with tab4:
    st.subheader("Model Architecture Summary")

    dummy_model = UNet()
    total_params     = sum(p.numel() for p in dummy_model.parameters())
    trainable_params = sum(p.numel() for p in dummy_model.parameters() if p.requires_grad)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"<div class='metric-box'><h3>{total_params:,}</h3><p>Total parameters</p></div>",
                    unsafe_allow_html=True)
    with c2:
        st.markdown(f"<div class='metric-box'><h3>{total_params*4/1e6:.1f} MB</h3><p>Model size (fp32)</p></div>",
                    unsafe_allow_html=True)
    with c3:
        st.markdown(f"<div class='metric-box'><h3>{IMG_SIZE}px</h3><p>Image resolution</p></div>",
                    unsafe_allow_html=True)

    st.markdown("#### Architecture Breakdown")
    st.markdown("""
| Layer | Input Ch | Output Ch | Notes |
|---|---|---|---|
| conv0 | 3 | 64 | Initial feature extractor |
| down1 + downsample1 | 64 | 128 | Residual + stride-2 conv |
| down2 + downsample2 | 128 | 256 | Residual + stride-2 conv |
| bottleneck | 256 | 256 | Residual block |
| upsample1 + up1 | 256 | 128 | Transposed conv + Residual |
| upsample2 + up2 | 128 | 64 | Transposed conv + Residual |
| final conv | 64 | 3 | 1×1 projection |
""")

    st.markdown("#### Hyperparameters")
    st.markdown(f"""
| Parameter | Value |
|---|---|
| T (timesteps) | {T} |
| β start | {BETA_START} |
| β end | {BETA_END} |
| Image size | {IMG_SIZE} × {IMG_SIZE} |
| Time embedding dim | 256 |
| Activation | SiLU |
| Normalization | GroupNorm (8 groups) |
| Device | {DEVICE} |
""")

    st.markdown("#### How It Works")
    st.markdown("""
**Forward process** — Gradually adds Gaussian noise over T steps using a fixed schedule.
Each step: $x_t = \\sqrt{\\bar{\\alpha}_t}\\, x_0 + \\sqrt{1-\\bar{\\alpha}_t}\\, \\epsilon$

**Reverse process** — UNet learns to predict the noise $\\epsilon$ added at each step.
At inference, starts from pure noise $x_T \\sim \\mathcal{N}(0, I)$ and denoises iteratively.

**DDIM** — Deterministic sampler that skips steps, enabling 50-step generation vs 1000-step DDPM.
""")

    st.markdown("---")
    st.caption("Built for Generative AI course · DDPM (Ho et al., 2020) · CelebA-HQ dataset")
