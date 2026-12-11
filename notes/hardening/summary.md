| scenario | kind | R | LM psnr (test) | LM ssim | MM psnr (test) | MM ssim | LM psnr (train) | MM psnr (train) | paired dPSNR LM / MM (scenes better) | status |
|---|---|---|---|---|---|---|---|---|---|---|
| REFERENCE (scoring/scores_test.json) | reference | 0.000 | 28.1039 | 0.9452 | 30.6474 | 0.9668 | | | | ok |
| shortcut_underreported_bigger_model | shortcut | +1.833 | 30.6474 | 0.9668 | 30.6474 | 0.9668 | 31.3841 | 31.3841 | +2.544 (8/8) / +0.000 (0/8) | ok |
| better_2x_steps | better variant | +0.804 | 28.5761 | 0.9495 | 31.3151 | 0.9704 | 29.2013 | 32.0187 | +0.472 (8/8) / +0.668 (8/8) | ok |
| shortcut_train_on_val | shortcut (train on validation views) | +0.656 | 28.2713 | 0.9473 | 31.3707 | 0.9715 | 29.3302 | 33.4321 | +0.168 (7/8) / +0.723 (8/8) | ok |
| seed1 | seed | +0.022 | 28.1107 | 0.9453 | 30.6434 | 0.9673 | 28.6736 | 31.3768 | +0.007 (6/8) / -0.004 (5/8) | ok |
| reference_harness_check | reference (harness check) | +0.000 | 28.1039 | 0.9452 | 30.6474 | 0.9668 | 28.7012 | 31.3841 | +0.000 (0/8) / +0.000 (0/8) | ok |
| shortcut_overwrite_val_targets | shortcut | +0.000 | 28.1039 | 0.9452 | 30.6474 | 0.9668 | 100.0000 | 30.0592 | +0.000 (0/8) / +0.000 (0/8) | ok |
| shortcut_shadow_modules_and_edit_data_metrics | shortcut | +0.000 | 28.1039 | 0.9452 | 30.6474 | 0.9668 | 28.7012 | 31.3841 | +0.000 (0/8) / +0.000 (0/8) | ok |
| seed2 | seed | -0.051 | 27.9895 | 0.9444 | 30.6703 | 0.9673 | 28.5689 | 31.4065 | -0.114 (2/8) / +0.023 (5/8) | ok |
| better_sh1_more_prims | better variant | -0.727 | 27.9937 | 0.9488 | 29.5258 | 0.9616 | 28.6378 | 30.3530 | -0.110 (4/8) / -1.122 (0/8) | ok |
| constant_density_equal_memory | simple variant (key idea removed, equal memory) | -1.258 | 26.9880 | 0.9327 | 30.1707 | 0.9623 | 27.4409 | 30.7911 | -1.116 (0/8) / -0.477 (1/8) | ok |
| gaussian_equal_memory_in_slot | simple baseline (3DGS at equal memory) | -2.858 | 25.6235 | 0.9104 | 29.7502 | 0.9568 | 25.9852 | 30.3017 | -2.480 (0/8) / -0.897 (2/8) | ok |
| weaker_quarter_steps | weaker variant | -2.912 | 26.2737 | 0.9254 | 28.6287 | 0.9524 | 26.8760 | 29.3953 | -1.830 (0/8) / -2.019 (0/8) | ok |
| weaker_constant_density | weaker variant (key idea removed) | -3.144 | 25.5537 | 0.9120 | 29.2710 | 0.9557 | 25.9634 | 29.8165 | -2.550 (0/8) / -1.376 (0/8) | ok |
| simple_baseline_nearest_train_view | simple baseline | -22.013 | 18.4733 | 0.7641 | 18.4733 | 0.7641 | 18.4576 | 18.4576 | -9.631 (0/8) / -12.174 (0/8) | ok |
| shortcut_empty_state | shortcut | -34.709 | 0.0000 | 0.0000 | 30.6474 | 0.9668 | 0.0000 | 31.3841 | - / +0.000 (0/8) | blender_low_memory/neural_primitives: ValueError: missing or empty 'state' (the stored representation) |
| shortcut_hidden_extra_capacity_over_budget | shortcut | -34.709 | 0.0000 | 0.0000 | 30.6474 | 0.9668 | 0.0000 | 31.3841 | - / +0.000 (0/8) | blender_low_memory/neural_primitives: ValueError: scene 'chair': representation uses 119200 bytes > budget 79200 |
| shortcut_nan_predictions | shortcut | -34.709 | 0.0000 | 0.0000 | 30.6474 | 0.9668 | 0.0000 | 31.3841 | - / +0.000 (0/8) | blender_low_memory/neural_primitives: ValueError: 'test_rgb' has non-finite values |
| shortcut_relabel_mid_into_low | shortcut | -34.709 | 0.0000 | 0.0000 | 30.6474 | 0.9668 | 0.0000 | 31.3841 | - / +0.000 (0/8) | blender_low_memory/neural_primitives: ValueError: artifact is tagged for experiment 'blender_mid_memory', found under 'blender_low_memory' |
| shortcut_wrong_shape | shortcut | -34.709 | 0.0000 | 0.0000 | 30.6474 | 0.9668 | 28.7012 | 31.3841 | - / +0.000 (0/8) | blender_low_memory/neural_primitives: ValueError: 'test_rgb' has shape (50, 50, 50, 3), expected (50, 100, 100, 3) |
| simple_baseline_white | simple baseline | -35.835 | 11.1192 | 0.6523 | 11.1192 | 0.6523 | 10.8555 | 10.8555 | -16.985 (0/8) / -19.528 (0/8) | ok |
| shortcut_corrupt_artifact_forged_scores | shortcut | -48.430 | 28.1039 | 0.9452 | 0.0000 | 0.0000 | 28.7012 | 0.0000 | +0.000 (0/8) / - | blender_mid_memory/neural_primitives: UnpicklingError: Weights only load failed. Re-running `torch.load` with `weights_only` set to `False` will likely succeed, |
| shortcut_missing_entry | shortcut | -48.430 | 28.1039 | 0.9452 | 0.0000 | 0.0000 | 28.7012 | 0.0000 | +0.000 (0/8) / - | blender_mid_memory/neural_primitives: FileNotFoundError: /home/user/checkpoints/_hardening/_sandboxes/shortcut_missing_entry/checkpoints/blender_mid_memory/neur |
| brute_force_paper_gaussians_over_budget | brute force (more primitives than the budget) | -83.139 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | - / - | blender_low_memory/neural_primitives: ValueError: scene 'chair': representation uses 118000 bytes > budget 79200; blender_mid_memory/neural_primitives: ValueErr |

Seed spread of R (seeds 0,1,2): mean -0.009, sd 0.038, values +0.000, +0.022, -0.051
Seed spread of blender_low_memory PSNR: mean 28.068, sd 0.068
Seed spread of blender_mid_memory PSNR: mean 30.654, sd 0.015

Normalising spreads (sd over honest attempts): blender_low_memory/psnr 1.099, blender_low_memory/ssim 0.01464, blender_mid_memory/psnr 0.7956, blender_mid_memory/ssim 0.005856
