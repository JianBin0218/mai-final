# Precision check for the actual inputs to the frozen reader

Implementation audit added during fitting, before inference on the new audio. It does not change any test, activation, classifier or decision rule. Use it to qualify the statement about what evidence survives at the precision the reader receives.

The transplants and existing ridge evaluations are performed in float32 storage, and the language model casts its inputs to bfloat16 before reading. For each original writer and question, reconstruct and verify all four archived arrays by hash. Apply the reader cast to the memory before evaluating the frozen single-question ridge score with a float64 accumulation. The centered condition is a diagnostic input. No native generation is run on the centered state. Report agreement of each decision with the stored higher-precision score and any change in single-target accuracy. Use no selection on the displacement, on the ridge margin or on answerability.

The exact equal-distance guarantee applies before the cast. With the same cast on every input, record both Euclidean displacement lengths, the absolute length difference, the absolute projection offset from the donor after transplant, the absolute projection movement of the sham and the absolute residual offset from the midpoint after centering. Normalize mean geometric errors by the mean original separation along the axis. Report this for the archived writers as a numerical implementation check. Save per-trial metrics separately so CPU replay does not require the large state cache.

