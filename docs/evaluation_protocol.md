# Current evaluation protocol

Controlled alignment and autonomous alignment are reported separately. Ground-truth progress is loaded by evaluators after inference. The current synthetic building target uses summed component material quantities, including overlaps, with separate building IDs across train, validation and test. The established Phase 6.5 comparison evaluated the two branches on the same component records, with an explicit observed-frontier assumption for SD-DPM.

Point-estimate metrics must report the number of available estimates, unavailable estimates and the selection policy. The current analytical intervals are `[0, 1]` and provide no informative uncertainty. External baselines, broader observation conditions and publication-scale statistical evaluation remain unverified.
