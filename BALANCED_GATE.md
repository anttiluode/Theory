# Balanced gate: does inhibition change semantic choice?

Follow-up to ADAPTIVE_GATE.md. The previous yes/no intervention mostly shifted answer bias and had no accuracy crossover. This pilot changes the answer instrument before adding complexity to the gate. No LM weights are trained.

Run from Theory:
```bat
git pull --ff-only
python3.13 balanced_gate.py --device cuda
```
Use --batch-size 1 if necessary. --self-test is NumPy-only; --smoke uses a tiny random Qwen3 and does not constitute a real result. Outputs are separate from the previous experiment.

## Fixed design
- Same Iris bank, item-disjoint calibration/test split (seed 2801), same-family identity distractors and different-family category distractors. Two calibration phrasings and two held-out phrasings. Each item/task/frame/distractor pair is shown twice with A/B options reversed. Correct answer positions are exactly balanced. Options precede the item so its activation can encode the task. Score next-token leading-space A versus B (verify distinct single tokens). No chat template. This is a small familiar-family pilot, not a general ontology test.
- At the same middle decoder block as Adaptive Gate, use 512 disjoint generic words to fit centered PCA. Candidate edits are full removal of PC1, PC2 or PC3, separately, at the item token only. The original model is unchanged. Choose one direction on calibration only: maximize the smaller of the two counts of strict both-order accuracy rescues (ON rescues OFF and OFF rescues ON); break ties by pair-level log-probability oracle gain above the better constant action, then lower PC index. Even if no crossover occurs, freeze the selected candidate for diagnostic held-out evaluation.
- Learn the same standardized ridge reward predictor as Adaptive Gate, penalty 0.1, from paired calibration ON/OFF gold conditional log-probability differences. Features are task, signed/absolute selected PC coordinate, centered RMS and task interactions. Live policy intervenes when predicted reward is positive. No gold, output logits, word IDs or held-out information enter the decision.
- Baselines: always OFF, always ON, category only, calibration task-only policy, global calibration mean A-minus-B shift applied to OFF logits, task-specific calibration shifts, and the same learned gate flags applied to task-specific shifts instead of changing activations. These offset baselines are fit on calibration, not test. Verify live actions and margins against paired replay (tolerance 0.04).
- Report conditional log-probability, ordinary accuracy, strict both-orders correct accuracy, order-symmetrized gold margin, edit rate, per-task decisions, and strict accuracy crossover. Symmetrized margin is the mean of the two gold-oriented margins; a constant A/B bias cancels. Pair oracle selects the better action for both orientations jointly; single-prompt oracle is also reported separately. Neither is deployable.
- Pass requires all: positive lower endpoint of the paired item bootstrap (3000 draws, seed 2801) against the best baseline inside each draw for mean conditional gold log-probability; both actions used within at least one held-out task; at least one held-out strict both-order accuracy rescue in each direction for the selected intervention; and learned strict both-order accuracy greater than every baseline. Report each requirement independently. A miss remains a miss. No post-test selection.
- This controls simple output bias, not all prompt artifacts or arbitrary order-dependent bias. A pass would justify a larger test, not show a biological mechanism or general model improvement. Direction selection and gate fitting share calibration; held-out words and phrasings are not used in either.

## Outputs
runs/balanced_gate_qwen/{summary.json,pairs.json,fitted.json,basis.npz}; smoke uses its own directory. The fitted file saves the candidate selection metrics and gate; pairs record selected ON/OFF margins, pre-action features and live test choices. Existing Adaptive Gate outputs are untouched.
