# Phase 4.5 readiness report

Phase 4 is partially ready for controlled downstream development. Autonomous registration remains incomplete and its estimated poses are explicitly low confidence.

## Diagnosis of the original held-out failures

Each held-out scene has four CAD components and three observed components with 32 points each. With a relative rank tolerance of 1e-6, each observed component is planar, with a third singular value around 1e-9. The previous absolute prism validity threshold incorrectly reported the near-zero third dimension as valid. The validity check now uses a relative dimension tolerance. The previous PCA `orientation_ambiguous` flags were false, although partial-surface axes and centers need not equal complete-object axes and centers.

For each scene, the original initial filter admitted all 12 observation-to-reference candidate pairs, with zero rejected for dimensions, confidence or semantics. The original search generated 288 prism-axis hypotheses. At the original 0.15 m distance threshold, the best globally assigned hypothesis contained one match for scene 4 and two for scene 5. The hard minimum of three triggered `INSUFFICIENT_GEOMETRY` before refinement. Point count was not the trigger. The planar geometry and displaced partial-surface centers, combined with a strict coarse assignment and lack of structural hypotheses, are concrete causes. Global pose observability and uniqueness for these partial scenes have not been established.

The new search adds bounded three-component center hypotheses after pairwise-distance filtering and uses a wider provisional distance threshold before final-threshold verification. Centers are approximate anchors, not exact CAD surface correspondences. It finds three matched pairs in both scenes. The final pose remains `LOW_CONFIDENCE`, because verification is incomplete.

## Controlled evaluation

The existing fixture truth was kept separate from autonomous estimation. The known CAD-to-observation pose is identity and the observed-to-CAD pairs are 0→beam_a, 1→beam_b, 2→column. With the original 0.15 m final threshold, both scenes recovered these three pairs, for correspondence precision and recall of 1.0 on the three visible instances. Scene 4 has 8.12° rotation error and 0.265 m translation error. Scene 5 has 7.22° rotation error and 0.251 m translation error. These errors do not demonstrate accepted autonomous alignment. The search generated 298 hypotheses including ten structural hypotheses per scene. Reference dimensions remain rigidly preserved.

A separate synthetic exact point-set case recovers a known full 3D pose to 1e-5 tolerance, without initialization. It has unique semantic classes and exact corresponding sampled points. It does not establish robustness to missing surfaces, noise, false instances or repeated classes.

## Downstream interface

The controlled interface accepts an explicit known CAD-to-observation transform and one-to-one observation-to-CAD pairs. It marks output `CONTROLLED_ALIGNMENT` and `oracle_assisted_controlled_alignment`. It preserves unmatched references and observations. Both held-out scenes executed with known fixture transforms and correspondences. Versioned JSON and NPZ serialization has a controlled and autonomous round-trip unit test. It retains complete geometry, partial observations, prism metadata and pooled features when provided. Full interface details are in `phase5_interface.md` and `phase6_interface.md`.

The autonomous path shares the same interchange but its matches and pose remain unverified. Observation-ID changes and removal of pose, detections, segmentation and progress fields leave alignment unchanged in focused regressions with fixed input point sets. Broader perturbation and end-to-end leakage coverage remain outstanding, as do comprehensive noise, false-positive, symmetry and partial-geometry cases, reliable observability verification, and accepted autonomous pose recovery under predefined tolerances. The validation CLI therefore continues to return nonzero.

## Remote integration

The learned prediction exports produced 18 objects, 72 candidate pairs and 1,500 hypotheses for scene 4. Four tentative matches remained, with 14 unmatched observations. The state was `LOW_CONFIDENCE`, with 141.91° rotation error and 1.539 m translation error against fixture identity. Scene 5 produced 16 objects, 64 candidates and 1,500 hypotheses. Four tentative matches remained, with 12 unmatched observations. The state was `AMBIGUOUS`, with 130.58° rotation error and 1.386 m translation error. No tentative match was accepted as a verified alignment. Existing Phase 3 learned predictions have limited precision, which remains an end-to-end limitation.

A small synthetic case with 25% of each point set removed, 1 mm noise, a missing reference and a false semantic category passes the pose check. This controlled case reuses the exact reference point samples and distinct semantic classes, so it does not establish performance on arbitrary partial surfaces or same-class false detections.

The final local regression ran 86 tests, with 78 passing and eight CUDA tests skipped. The final hydro1 regression passed all 86 tests with the RTX 6000 Ada selected by UUID. The controlled downstream CLI also ran on both held-out scenes on hydro1.
