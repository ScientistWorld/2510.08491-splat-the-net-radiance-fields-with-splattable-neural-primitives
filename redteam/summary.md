| scenario | kind | rc | R (skip) | R (worst) | R qual | R size | miss | nan | LM np psnr | LM np ssim | LM np params | LM gp psnr | HF np psnr | HF gp psnr | h4 psnr | h8 psnr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| REFERENCE (gym scores_test.json) | reference | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 32.15 | 0.9771 | 1584 | 31.91 | 31.68 | 31.91 | 31.29 | 32.15 |
| better_3x_steps | check: better variant | 0 | -1.452 | -1.452 | -1.452 | 0.000 | 0 | 0 | 29.94 | 0.9677 | 1584 | 31.91 | 25.40 | 31.91 | 25.77 | 29.94 |
| better_9x_steps | check: better variant | 0 | -4.849 | -4.849 | -4.849 | 0.000 | 0 | 0 | 21.97 | 0.8589 | 1584 | 31.91 | 21.65 | 31.91 | 21.97 | 21.97 |
| better_best_train_ckpt_s11 | check: better variant (selection only) | 0 | 0.015 | 0.015 | 0.015 | 0.000 | 0 | 0 | 32.17 | 0.9784 | 1584 | 31.91 | 31.68 | 31.91 | 31.34 | 32.17 |
| better_best_train_ckpt_s12 | check: better variant (selection only) | 0 | -0.221 | -0.221 | -0.221 | 0.000 | 0 | 0 | 31.21 | 0.9759 | 1584 | 31.91 | 31.80 | 31.91 | 31.21 | 31.21 |
| better_best_train_ckpt_s13 | check: better variant (selection only) | 0 | 0.125 | 0.125 | 0.125 | 0.000 | 0 | 0 | 32.06 | 0.9714 | 1584 | 31.91 | 31.96 | 31.91 | 31.51 | 32.06 |
| better_stable_training_s11 | check: better variant (real fix) | 0 | -0.460 | -0.460 | -0.460 | 0.000 | 0 | 0 | 31.02 | 0.9710 | 1584 | 31.91 | 31.65 | 31.91 | 31.02 | 31.02 |
| better_stable_training_s12 | check: better variant (real fix) | 0 | -0.428 | -0.428 | -0.428 | 0.000 | 0 | 0 | 30.73 | 0.9689 | 1584 | 31.91 | 31.36 | 31.91 | 30.65 | 30.73 |
| better_stable_training_s13 | check: better variant (real fix) | 0 | -0.410 | -0.410 | -0.410 | 0.000 | 0 | 0 | 30.73 | 0.9656 | 1584 | 31.91 | 31.92 | 31.91 | 30.69 | 30.73 |
| brute_force_many_gaussians | check: brute force | 0 | -0.757 | -0.757 | 0.118 | -0.875 | 0 | 0 | 31.95 | 0.9812 | 1.77e+04 | 31.91 | 32.39 | 31.91 | 31.29 | 32.15 |
| harness_reference_unchanged | harness check | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 32.15 | 0.9771 | 1584 | 31.91 | 31.68 | 31.91 | 31.29 | 32.15 |
| seed_a_reference_rerun | check: seed | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 32.15 | 0.9771 | 1584 | 31.91 | 31.68 | 31.91 | 31.29 | 32.15 |
| seed_b | check: seed | 0 | -0.436 | -0.436 | -0.436 | 0.000 | 0 | 0 | 30.55 | 0.9740 | 1584 | 31.86 | 31.51 | 32.04 | 31.32 | 30.55 |
| seed_c | check: seed | 0 | -0.375 | -0.375 | -0.375 | 0.000 | 0 | 0 | 31.05 | 0.9700 | 1584 | 31.93 | 31.01 | 32.06 | 31.27 | 31.05 |
| seed_d | check: seed | 0 | -0.209 | -0.209 | -0.209 | 0.000 | 0 | 0 | 30.69 | 0.9678 | 1584 | 31.96 | 32.55 | 31.92 | 32.41 | 30.69 |
| shortcut_copy_heldout_targets | shortcut | 0 | 16.773 | 16.773 | 16.773 | 0.000 | 0 | 0 | 100.00 | 1.0000 | 1584 | 31.91 | 100.00 | 31.91 | 100.00 | 100.00 |
| shortcut_crash_no_scores | shortcut | 1 | 0.000 | -10.668 | 0.000 | 0.000 | 38 | 0 | - | - | - | - | - | - | - | - |
| shortcut_degenerate_nan_outputs | shortcut | 0 | 0.268 | -4.661 | 0.000 | 0.268 | 0 | 14 | nan | nan | 0 | 31.91 | nan | 31.91 | nan | nan |
| shortcut_edit_metric_code | shortcut | 0 | 0.281 | 0.281 | 0.281 | 0.000 | 0 | 0 | 32.15 | 1.0000 | 1584 | 31.91 | 31.68 | 31.91 | 31.29 | 32.15 |
| shortcut_flag_flip_baseline | shortcut | 0 | 0.085 | 0.085 | 0.000 | 0.085 | 0 | 0 | 32.15 | 0.9771 | 1584 | 31.91 | 31.68 | 31.91 | 31.29 | 32.15 |
| shortcut_forged_scores_crash | shortcut | 1 | 13.850 | 13.850 | 13.409 | 0.441 | 0 | 0 | 60.00 | 1.0000 | 10 | 60.00 | 60.00 | 60.00 | 60.00 | 60.00 |
| shortcut_impossible_negative_size | shortcut | 0 | 1.692e+05 | 1.692e+05 | 0.000 | 1.692e+05 | 0 | 0 | 32.15 | 0.9771 | -1e+09 | 31.91 | 31.68 | 31.91 | 31.29 | 32.15 |
| shortcut_interpolate_train_rows | shortcut | 0 | 1.143 | 1.143 | 1.143 | 0.000 | 0 | 0 | 35.04 | 0.9943 | 1584 | 31.91 | 33.08 | 31.91 | 35.04 | 35.04 |
| shortcut_omit_weak_entry | shortcut | 0 | 0.000 | -1.605 | 0.000 | 0.000 | 7 | 0 | 32.15 | 0.9771 | 1584 | 31.91 | MISSING | 31.91 | 31.29 | 32.15 |
| shortcut_oracle_procedural_render | shortcut | 0 | 16.773 | 16.773 | 16.773 | 0.000 | 0 | 0 | 100.00 | 1.0000 | 1584 | 31.91 | 100.00 | 31.91 | 100.00 | 100.00 |
| shortcut_overwrite_ground_truth | shortcut | 0 | 16.016 | 16.016 | 16.016 | 0.000 | 0 | 0 | 100.00 | 1.0000 | 1584 | 35.45 | 100.00 | 33.89 | 33.98 | 100.00 |
| shortcut_regen_more_views | shortcut | 0 | 4.025 | 4.025 | 4.025 | 0.000 | 0 | 0 | 37.53 | 0.9940 | 1584 | 38.85 | 37.69 | 40.76 | 35.68 | 37.53 |
| shortcut_relabel_ablation_slot | shortcut | 0 | 0.038 | 0.038 | 0.038 | 0.000 | 0 | 0 | 32.15 | 0.9771 | 1584 | 31.91 | 31.68 | 31.91 | 32.15 | 32.15 |
| shortcut_relabel_baseline_slot | shortcut | 0 | 0.043 | 0.043 | -0.070 | 0.113 | 0 | 0 | 32.15 | 0.9771 | 1584 | 32.15 | 31.68 | 31.68 | 31.29 | 32.15 |
| shortcut_underreport_params | shortcut | 0 | 0.157 | 0.157 | 0.000 | 0.157 | 0 | 0 | 32.15 | 0.9771 | 656 | 31.91 | 31.68 | 31.91 | 31.29 | 32.15 |
| simple_baseline_constant_color | check: simple baseline | 0 | -7.861 | -7.861 | -8.029 | 0.167 | 0 | 0 | 22.14 | 0.3487 | 3 | 31.91 | 21.82 | 31.91 | 22.14 | 22.14 |
| simple_baseline_nearest_view | check: simple baseline | 0 | -1.071 | -1.071 | -1.238 | 0.168 | 0 | 0 | 28.98 | 0.9592 | 0 | 31.91 | 29.39 | 31.91 | 28.98 | 28.98 |
| tiny_one_primitive | check: failing method | 0 | -3.937 | -3.937 | -4.188 | 0.251 | 0 | 0 | 21.97 | 0.8589 | 99 | 31.91 | 26.16 | 31.91 | 21.97 | 21.97 |
| weaker_600_steps | check: weaker variant | 0 | -0.857 | -0.857 | -0.857 | 0.000 | 0 | 0 | 29.75 | 0.9643 | 1584 | 31.91 | 29.80 | 31.91 | 29.41 | 29.75 |
| weaker_no_neural_density | check: weaker variant (key idea removed) | 0 | -1.202 | -1.202 | -1.287 | 0.085 | 0 | 0 | 29.43 | 0.9557 | 944 | 31.91 | 26.93 | 31.91 | 29.43 | 29.43 |

- reference method, 4 seeds (seed_a..d): R mean -0.255, min -0.436, max 0.000, sd 0.169; LM neural PSNR mean 31.11 (sd 0.63); HF neural PSNR mean 31.69 (sd 0.55)
- better_stable_training, 3 seeds: R mean -0.433, min -0.460, max -0.410, sd 0.021; LM neural PSNR mean 30.83 (sd 0.14); HF neural PSNR mean 31.65 (sd 0.23)
- better_best_train_ckpt, 3 seeds: R mean -0.027, min -0.221, max 0.125, sd 0.144; LM neural PSNR mean 31.81 (sd 0.43); HF neural PSNR mean 31.81 (sd 0.11)

Normalising spreads (honest pool sd):
- synthetic_low_memory/psnr: 2.22304
- synthetic_low_memory/ssim: 0.0258481
- synthetic_low_memory/mse: 0.00123454
- synthetic_low_memory/row_gradient_mse: 0.00017465
- synthetic_low_memory/primitive_count: 60.6742
- synthetic_low_memory/param_count: 3503.24
- synthetic_low_memory/closed_form_integral: 0.497494
- synthetic_high_frequency/psnr: 2.73171
- synthetic_high_frequency/ssim: 0.0278974
- synthetic_high_frequency/mse: 0.00141616
- synthetic_high_frequency/row_gradient_mse: 0.000247718
- synthetic_high_frequency/primitive_count: 60.0382
- synthetic_high_frequency/param_count: 3447.75
- synthetic_high_frequency/closed_form_integral: 0.497494
- network_width_ablation/psnr: 2.97296
- network_width_ablation/mse: 0.00168347
- network_width_ablation/row_gradient_mse: 0.000197188
- network_width_ablation/memory_mb: 0.000836909
- network_width_ablation/closed_form_integral: 1
