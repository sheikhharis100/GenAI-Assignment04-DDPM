# Diffusion Models for High-Resolution Image Generation and Reconstruction

A Denoising Diffusion Probabilistic Model (DDPM) implemented from scratch in PyTorch, built for Generative AI (AI4009), FAST-NUCES, Spring 2026.

## Overview

Implements both the forward (noising) and reverse (denoising) diffusion processes from base PyTorch layers, no pretrained diffusion pipelines or Hugging Face Diffusers. Trained on CelebA-HQ (27,000 images) to both generate new face images from pure noise and reconstruct a target image starting from random noise.

## Architecture

- **Noise schedule:** linear beta schedule over 300 timesteps
- **Backbone:** custom U-Net with residual blocks, timestep embeddings, and down/upsampling layers, channel progression 64 -> 128 -> 256
- **Training objective:** predict the noise added at each timestep (MSE between predicted and actual noise)
- **Optimizer:** Adam, mixed-precision training to fit dual Kaggle T4 GPUs

## Results

Minimum training loss of 0.02097 reached at epoch 18.

| Task | PSNR | SSIM |
|---|---|---|
| Reconstruction (target image 1) | 21.53 dB | 0.6115 |
| Reconstruction (target image 2) | 10.47 dB | 0.1340 |

Reconstruction quality varies meaningfully by target image; the second target is a harder case for the current model and schedule.

## Deliverables Included

- Forward diffusion visualization (noising steps)
- Reverse diffusion visualization (denoising steps)
- Image-to-noise-to-image reconstruction task
- Unconditional generation from pure noise
- Gradio app for interactive generation and denoising-step visualization

## Stack

PyTorch, CelebA-HQ dataset, scikit-image (PSNR/SSIM), Gradio, trained on Kaggle (dual Tesla T4).

## Course Context

Generative AI (AI4009), FAST National University of Computer and Emerging Sciences, Spring 2026, Assignment 4.
