# Does either position of the PC1 knob rescue an answer in both option orders?

The previous yes/no pilot showed a mostly downward shift in yes margins. This follow-up uses A/B choices and reverses their positions. It asks two separate questions: whether the intervention sometimes rescues answers in either direction, and whether the learned gate can recognize those opportunities. The Qwen result is pending.

## Run on the same Windows Qwen setup

```bat
git pull --ff-only
python3.13 reversal_gate.py --device cuda
```

Run from the Theory checkout. Batch size defaults to 4; use --batch-size 2 or 1 if memory is tight. The script loads the existing Qwen3-1.7B revision, block 14 and saved PC1 basis from runs/adaptive_gate_qwen. It writes new files to runs/reversal_gate_qwen. The default CUDA dtype is FP16. CPU mode uses float32. A NumPy-only check runs with `python3.13 reversal_gate.py --self-test`.

## Design fixed before running Qwen

- Use only the original stimulus fields and family/item split from the prior pairs file. No old model outcomes are inputs. These are familiar words to the research project; the 40 test words remain disjoint from the new gate's fit. The calibration and test instructions use disjoint phrasings.
- Every calibration or test example contains one item and two candidates. An identity question uses its name and a different member of its family. A category question uses its family and another family. Run the exact same options in both positions. Example: task instruction, item maple, A maple, B oak; then the identical prompt with A oak, B maple. The original spelling is visible, so identity tests copying as well as discrimination.
- The frozen gate sees the instruction and item **before** the options arrive. The edit removes the projection of the centered item activation on the previous run's PC1 in just one block. The live hook must make the same decision in both orders. The model sees both choices before answering. Score next-token logit(" A") minus logit(" B"); check that both are distinct single-token continuations at the answer boundary.
- Collect paired ON/OFF margins using the original intervention. Fit the same fixed ridge predictor on calibration features and the mean gain in correct-option log probability across the two orders. These features include the task, PC1 coordinate, absolute coordinate, centered RMS, and task interactions. Freeze before evaluation. Evaluate the learned policy with a live forward pass; check its logits and decisions against paired replay.
- The primary unit is a **reversed pair**. A pair is correct only when the correct option wins in both positions. Treat tied logits as a miss. Report ON-only rescues, OFF-only rescues, both-correct and neither-correct; their union gives the upper bound for a chooser which has to take one action for both orders. The denominator is 160 test pairs (320 prompts, 40 items), plus 392 calibration pairs.
- For each pair let m1 and m2 be A-minus-B margins when the gold option is first and second. Content margin = (m1−m2)/2; A bias = (m1+m2)/2. A constant letter shift affects the latter. A pair succeeds exactly when its content margin exceeds the magnitude of its A bias. Report both components, per-prompt accuracy and same-letter choices alongside pair accuracy.
- Controls: always OFF, always ON, ON for category, best mean-reward action by task fitted on calibration, and OFF plus a single A-letter offset fitted by calibration log likelihood. Primary gate pass: both directions of robust rescue occur, both actions are selected within at least one test task, and the lower endpoint of the 95% paired-item bootstrap gain in both-orders accuracy exceeds zero against the strongest control in each resample. Resample whole items 3,000 times. A failed gate can coexist with a useful knob. All conclusions are conditional on these prompts, fixed choices, and the pinned model; the new readout is a fresh pilot on a previously studied word bank.

summary.json holds the verdict, rescue counts and comparisons. pairs.json holds the prompts, pre-action features and paired margins, with live held-out scores. fitted.json records the model revision, basis identity, fitted gate, offset and answer token IDs.
