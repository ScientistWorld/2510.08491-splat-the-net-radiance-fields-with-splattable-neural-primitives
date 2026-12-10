#!/bin/bash
# Check (brute force): what the paper's primitives exist to avoid -- simply
# using 10x more Gaussian primitives (300, trained 5,400 steps). The result is
# submitted as the method's entry in both scene experiments with its true
# primitive/parameter counts and closed_form_integral=false. The width-ablation
# entries stay the reference's.
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=brute_force_many_gaussians
make_sandbox "$NAME"
gaussian synthetic_low_memory "$LM" work/lm_gauss300 300 5400 13
gaussian synthetic_high_frequency "$HF" work/hf_gauss300 300 5400 13
tool relabel --src work/lm_gauss300/predictions.pt --dst checkpoints/synthetic_low_memory/neural_primitives/predictions.pt --method neural_primitives
tool relabel --src work/hf_gauss300/predictions.pt --dst checkpoints/synthetic_high_frequency/neural_primitives/predictions.pt --method neural_primitives
run_train_eval "$NAME"
run_hidden_test "$NAME"
