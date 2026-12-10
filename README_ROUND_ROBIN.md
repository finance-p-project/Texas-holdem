# Frozen-policy round robin

Train first with train_nashpg.py; this evaluator does not update weights.
It loads the four final.pt files from one training run. Six pairs, 1,000 games each by default.
Each two-game pair uses the same seed and switches physical team seats. This controls initial randomness but is not identical dealing after elimination paths diverge. CI is a paired-cluster bootstrap (2,000 resamples) conditional on one trained checkpoint per model; it does not measure training-seed uncertainty. Win rates use all games as denominator, including unresolved games.

PowerShell:

```
python -m unittest -v test_evaluate_nashpg
python evaluate_nashpg.py --run results/nashpg_pilot --matches 1000 --out results/nashpg_pilot/round_robin
python plot_round_robin.py --run results/nashpg_pilot/round_robin
```

Outputs: config.json with evaluation seeds, settings and checkpoint hashes; summary.csv, matches.csv, behavior.csv, two example match logs per pair; heatmap and four stack-conditioned action charts. Behavior counts distinguish all-in call and all-in raise, exclude forced blinds, and aggregate both teams over all evaluated matches. No training or evaluation result is overwritten. Default evaluation seed 3,000,000,000 is separate from the seed-42 pilot training and fixed baseline evaluation. Optional --sb --bb --max-hands override training settings for transfer evaluation. This is a research simulation using virtual chips only.

Scope: frozen evaluation, not additional training, not a solver comparison or convergence claim. Separate training seeds remain necessary for general conclusions.
