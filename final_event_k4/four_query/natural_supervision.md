# Secondary test with human labels

**When this was added.** We proposed this test after observing the first difference-weighted checkpoint of Qwen2-Audio. At specification time we had seen all three ordinary-distillation checkpoints and the first two difference-weighted checkpoints for fit 17. No new supervised training or inference on the 100 evaluation recordings had started. At epoch 2 the two methods scored 58.75% and 60.94% paired on the previously used 80 recordings. The earlier Wide writer on the same fit scored 65.94%. The two new writers answered yes on 30.94% and 29.38% of negatives versus 16.56% for Wide. The original [primary comparison](natural_protocol.md) and its model selection remain unchanged. This additional test uses more supervision. It cannot rescue a failed primary claim.

**Reason.** Increasing the relative weight of a change in score still asks the writer to reproduce the full reader's common response. Both terms are minimized by copying the teacher exactly. To test whether the change in score helps once an independent source provides the answer, remove the common response target altogether and compare two writers trained on the human answers. An additive teacher bias that is the same on both recordings cancels from this training signal. A bias specific to one recording need not cancel.

## One additional contrast

Use the [same support rows](evidence/natural/support.json), [their majority labels](evidence/natural/support_labels.json), and the full-audio scores already collected. The training code for the original two arms does not load this label projection. There are 1,110 positive and 778 negative questions. For a labelled stem $i$, use $w_i=1888/(2n_{y_i})$ to give each class the same total weight. For the original and exchanged recordings let $s_1,s_2$ be the stored yes-minus-no margins and $t_1,t_2$ their frozen full-audio counterparts. For $y\in\{0,1\}$ define

$$
L_{\rm labels}=w_i\log(1+\exp((1-2y_i)s_1)),
\qquad
L_{\rm labels+\Delta}=L_{\rm labels}+\tfrac14\left(\tfrac{(s_1-s_2)-(t_1-t_2)}{2}\right)^2.
$$

Only the original recording has an answer label. In particular, the exchange may also contain the queried event. There is no assumed negative for the replacement. The coefficient is fixed at 0.25 with no search. Average the losses over requests. The label-only control has zero loss gradient on every exchanged response. The additional gradient in the other arm sums to zero across the two responses. The [CPU test](natural_label_test.py) checks both facts and invariance to a common teacher offset.

The two arms use identical initial Wide weights, one order per stem per epoch, order reversal on subsequent epochs, batches of eight pairs, 236 updates per epoch, the same four-epoch cosine schedule and the same six seeds. Both execute the same 3,776 student requests per epoch in the experiment. The label-only control needs neither teacher scores nor the second call in an efficient implementation. The difference term uses the 7,552 existing full-audio training requests per reader. Neither arm changes the format, the four acoustic positions per call, or the native answer decision.

For each reader select one common epoch from 1, 2 and 4 by the average paired development accuracy of these two arms on fit 17, breaking ties in favor of the shorter run. Use that epoch for both arms on all six fits. Preserve the four-epoch learning rate schedule even on an early stop. Do not use either supervised arm to choose the primary objective or its epoch.

## Claims and budget

- Report both supervised methods separately. Relative to Matched, the prior, Wide, text, exchanged audio, simple controls and raw, use the same five task criteria, improvement tests, confidence procedures and thresholds as the [original protocol](natural_protocol.md).
- The specific teacher claim is that adding the recording-difference penalty improves paired answer accuracy over the label-only control. Require a positive lower 95% limit for Label+Δ minus Label in both resampling schemes on both readers. Assess the change in recording-difference error separately by requiring a negative upper limit. If the learning methods help but this contrast fails, the evidence does not isolate a benefit of the teacher.
- These secondary intervals are pointwise. There is no selection of a winning supervised method on held-out data. Report single-reader outcomes as such. Keep the original chronological distinction and report failed tests.
- There are now 37 files per recording per reader during evaluation. The twelve extra files come from these two methods and six fits. Every alternative is independently evaluated with one file per recording and one native call per question. The 25 previously planned alternatives, the encoder pass, references, prompt ordering and bootstrap draws are unchanged.
