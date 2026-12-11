# Preliminary Phase 4 perception interface

`yolo_pro3d.perception.postprocess.decode_scene(predictions)` returns `ScenePredictions` with decoded `BoxPrediction` detections, `ObservedObject` groups, unmatched detections, semantic classes and instance IDs. A detection has batch sample index, class ID, confidence, XYZ center and dimensions, and a 3×3 local-axis rotation in the observation model frame. An observed object has sample index and sample ID, local instance ID, predicted class, segmentation confidence, optional associated learned detection, original point indices, observed XYZ points, observed centroid, PCA bounding prism, pooled mean/max point features and coordinate frame. A prism's `valid` and `orientation_ambiguous` flags describe degeneracy and ambiguity.

`ScenePredictions.cad_context` preserves working CAD geometry separately. Full CAD components, original meshes, CAD prisms and optional initial transforms remain in the caller's prepared dataset sample. An initial pose must be available at inference time and is an initialization rather than an alignment result. The interface never relies on ground-truth component correspondences.

`scripts/infer_perception.py` writes a JSON record and NumPy NPZ per sample. JSON includes sample ID, model frame and unit, detections, per-object observed prism information and unmatched detection count. NPZ contains valid-point semantic and instance predictions with original point indices, plus points, original indices and pooled features for each predicted object. This interface is preliminary pending the remaining Phase 3 acceptance tests and real-data validation.

## Controlled versus learned input modes

`tests/fixtures/perception_scenes/*_truth.json` contains explicitly labeled oracle identities and known synthetic scan-to-CAD transforms. `scripts/export_controlled_geometry.py` exports oracle-assisted point sets into JSON/NPZ for algorithm-only testing. These are evaluation fixtures. `scripts/infer_perception.py` exports actual learned outputs without using labels, and must be used for end-to-end prediction evaluation. The two modes must not be mixed when reporting model performance.

Association maximizes contained observed-point counts globally for same-class detections and masks; confidence resolves equal-count choices. Unmatched detections and unmatched segmented objects remain explicit. Observed prisms may be planar, collinear or point-like and carry validity flags.
