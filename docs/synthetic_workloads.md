# Procedural building workload prototype

`scripts/generate_building_workloads.py` generates two-floor buildings by default with columns, beams, walls and slabs represented as box meshes. Construction follows a fixed component order. At each requested stage, at most one component is partially constructed along its configured axis. The partial box is generated before surface observations are sampled and perturbed with Gaussian noise. The generator verifies its constructed mesh volume and stores per-component labels separately from aligned-scene inference files.

Global completion is the sum of component material volumes times component completion divided by the sum of reference component material volumes. This is a component-quantity convention. The simple meshes can overlap at structural intersections, so the denominator is not a geometric union volume. The generated stages are deterministic synthetic constructions, not observed construction histories. Separate building IDs are used for train, validation and test. The prototype lacks viewpoint simulation, robust occlusion and outlier variants, Phase 3 training annotations, dataset checksums and complete workload validation.

Example

```sh
python scripts/generate_building_workloads.py --output-dir /tmp/buildings --floors 2 --scenes-per-split 1
python scripts/evaluate_building_pilot.py --dataset /tmp/buildings --split test --output /tmp/building-pilot.json
```

The pilot assumes an observable growth frontier for every component. That is an explicitly privileged visibility assumption and must be reported separately from autonomous inference.
