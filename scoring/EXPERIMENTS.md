# Experiment Overview

## blender_low_memory
Can a radiance-field representation that is only allowed a very small number
of bytes per scene still render unseen viewpoints of real benchmark objects
well? This experiment uses the eight NeRF Synthetic scenes at reduced
resolution. It measures held-out image fidelity (PSNR, SSIM) while enforcing a
hard per-scene memory budget, so a better score has to come from using the
same memory more effectively, not from using more of it. A 3D Gaussian
Splatting representation at the same memory serves as the comparison point.

## blender_mid_memory
The same question at a budget five times larger. It checks that an advantage
at the tightest budget still holds when there is more room for detail, and that
improvements are not tuned to a single budget.
