# One intervention, one learned gate

Can a frozen Qwen3 answer identity and category questions better by learning when to suppress one activation direction? This is a local behavioral test. A change in nearest-neighbor category purity in Maatuska motivated the knob. The score here comes from the model's own next-token answers. The real-model run is pending.

## Windows / RTX 3060

From an up-to-date checkout of Theory, use the Python environment that already runs your Qwen experiments. The default loads Qwen/Qwen3-1.7B in FP16 on CUDA with batch size 4. The experiment uses NumPy, CUDA PyTorch and Transformers with Qwen3 support (your 4.56.x installation). The first real run needs the model cached or downloadable. You can also pass a local Hugging Face checkpoint directory with --model.

```bat
git pull --ff-only
python3.13 adaptive_gate.py --device cuda
```

Run the checks independently if desired:

```bat
python3.13 adaptive_gate.py --self-test
python3.13 adaptive_gate.py --smoke
```

The first check uses NumPy only. The second exercises the actual hook, held-out live routing, scoring and file outputs with a small randomly initialized Qwen3 on CPU, without downloads. Smoke output goes to its own folder. Use --batch-size 1 if CUDA memory is tight. Use a fresh --out folder to keep multiple runs.

## Frozen pilot design

- The words come from Theory's Iris bank. Filter for clean single item tokens, exclude the existing shot-item exclusions, and keep families with at least four eligible members. Within each family, hold out one third (at least two). Identity foils come from the same family and split. Category foils are other represented families. The same item receives two positive and two negative questions per frame, evenly divided between identity and category. Identity tests exact name matching and can be solved by copying. Category labels recur across splits.
- Calibration and test have disjoint item words, identity foils and question templates. Test families are familiar. The question and candidate appear before the item, so the item-position activation can reflect the question. All arms use the same plain yes/no completion and tokenization.
- At the output of decoder block 14 of 28 on default Qwen3, fit centered PC1 to item-slot activations of 512 generic vocabulary words in a neutral frame. Bridge supplies the deterministic vocabulary selection, excluding task-bank words, family names and shot words. The pre-edit vector is h, vocabulary mean m and unit PC v. ON replaces only that item's activation with h − v·((h−m)ᵀv). OFF leaves the forward pass untouched. Downstream layers compute normally. This edits one slot in one layer; other positions and residual paths can carry related information around it.
- Measure both ON and OFF for every calibration question. Combine leading-space yes/Yes and no/No logits via logsumexp. The reward is the change in gold log probability conditional on those two classes. This can measure changes when the argmax stays the same; binary accuracy is reported separately.
- Standardized ridge regression (fixed penalty 0.1, unpenalized intercept) predicts that reward using only task type, signed and absolute centered PC1 coordinate, centered hidden-state RMS, and their task interactions. Intervention is chosen when predicted gain exceeds zero. The live hook sees no gold label, post-edit logits, test reward, word ID or family ID. No LM weights change. Paired calibration supplies feedback about actions that a previously learned gate would have skipped.
- Freeze the PCA, fitted policy and within-task mean calibration rewards before scoring the test split. Test both counterfactuals for evaluation, then run the learned gate live in a single forward pass per prompt. Verify its actions and logits against the paired replay; abort if the maximum absolute yes/no margin difference exceeds 0.04. Primary learned-policy scores use the actual live logits.
- Compare with always OFF, always ON, ON only for category, and a task-only learned policy (ON whenever that task's mean calibration reward is positive). Report true-class log probability, accuracy, action fraction, tested oracle headroom, and per-task helped/hurt counts. A pass requires a positive lower endpoint of the 95% paired item bootstrap for the gain over the strongest baseline, plus both actions used on held-out questions within at least one task. Fixed 3,000 resamples. The comparison uses the best baseline in each resample. The interval describes sampling held-out items within this small bank, not generalization to arbitrary families or prose.
- This is supervised calibration of a frozen policy. There is no online test-time exploration, literal cortical simulation or claim about the biological source of an effect. If the oracle headroom is tiny, even perfect routing cannot buy much with this knob. If the task-only policy ties, these features have not earned their place.

## Outputs

The default run writes runs/adaptive_gate_qwen/summary.json (primary verdict, comparisons and oracle), pairs.json (every question, both margins, pre-action features and held-out live choices), fitted.json (model metadata, PCA vocabulary, calibration rule and gate coefficients) and basis.npz (mean and direction). The directory is created on demand. Rerunning with the same output directory replaces these files. Pass --revision to pin the Hugging Face checkpoint explicitly; the resolved revision is recorded when available.

[Maatuska Qwen report](https://github.com/anttiluode/Maatuska/blob/main/results_qwen/REPORT.md) · [Earlier interventions](BRIDGE.md) · [Iris gate](IRIS.md)
