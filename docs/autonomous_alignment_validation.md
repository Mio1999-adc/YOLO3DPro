# Autonomous alignment validation status

Phase 4 remains unresolved. Existing controlled held-out scenes previously produced 8.12° / 0.265 m and 7.22° / 0.251 m errors and `LOW_CONFIDENCE`. Learned-perception alignment was substantially worse. The registration code still refuses to mark these cases successful.

A bounded multi-start ICP refinement experiment was attempted during this audit. On the same two existing scenes it returned approximately 4.56° / 0.473 m and 3.76° / 0.044 m. Although rotation improved, translation worsened on the first scene. The experimental change was removed and the established implementation was preserved. These observations do not constitute an independent validation or threshold-tuning study.
