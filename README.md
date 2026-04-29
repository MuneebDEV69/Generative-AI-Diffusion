# 🎯 Assignment 4 — Denoising Diffusion Probabilistic Models (DDPM)

**Course:** Generative AI (AI4009)  
**Semester:** Spring 2026  
**Platform:** Kaggle (Training) | Local (Inference: MPS / CUDA / CPU)

---

## 📌 Overview

This project implements a **Denoising Diffusion Probabilistic Model (DDPM)** for generating and reconstructing high-resolution face images using the **CelebA-HQ dataset (128×128)**.

The model learns to generate realistic images by **reversing a gradual noising process**. Starting from pure Gaussian noise, it iteratively denoises to produce high-quality face images.

---

## 🧠 Core Concept

Diffusion models work in two phases:

### 🔹 Forward Process (Diffusion)
Gradually adds noise to an image over multiple timesteps.

### 🔹 Reverse Process (Denoising)
A neural network learns to remove noise step-by-step to reconstruct the original image.

---

## ⚙️ Methodology

### 1️⃣ Forward Diffusion (Noising)

A clean image \( x_0 \) is corrupted over \( T = 300 \) timesteps:

\[
q(x_t \mid x_0) = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)
\]

- Uses **cosine noise schedule**
- Adds controlled Gaussian noise progressively

---

### 2️⃣ Reverse Diffusion (Denoising)

A **U-Net model** learns to predict noise:

\[
\epsilon_\theta(x_t, t)
\]

- Starts from random noise \( x_T \)
- Iteratively reconstructs image back to \( x_0 \)

---

## 🏗️ Model Architecture

### 🔹 U-Net Design

| Component | Description |
|----------|------------|
| Input / Output | 128×128 RGB Images |
| Base Channels | 64 → 128 → 256 |
| Residual Blocks | 2 per level |
| Time Embedding | Sinusoidal + MLP |
| Attention | Self-attention at bottleneck |
| Downsampling | Strided Convolution |
| Upsampling | Nearest + Convolution |

---

## ⚡ Training Configuration

| Parameter | Value |
|----------|------|
| Dataset | CelebA-HQ (20K images) |
| Timesteps | 300 |
| Epochs | 30 |
| Batch Size | 16 |
| Optimizer | AdamW |
| Learning Rate | 2e-4 |
| Precision | Mixed Precision (FP16) |
| Hardware | Dual GPU (T4) |

---

## 🧪 Implemented Tasks

### ✅ Forward Diffusion Visualization
- Shows progressive noising of images

### ✅ Unconditional Image Generation
- Generate faces from pure noise

### ✅ Image Reconstruction
- Corrupt image → reconstruct via diffusion

### ✅ Quantitative Evaluation
- PSNR (Peak Signal-to-Noise Ratio)
- SSIM (Structural Similarity Index)

### ✅ Interactive App
- Built using Gradio

---

## 🖥️ Gradio Application

The project includes an interactive inference app with two modes:

### 🔹 Generate from Noise
- Select number of images (1–5)
- View denoising steps

### 🔹 Image Reconstruction
- Upload an image
- Select noise level
- Visualize reconstruction process

---

## ▶️ Running the App

### Step 1: Setup Environment
```bash
source .venv/bin/activate