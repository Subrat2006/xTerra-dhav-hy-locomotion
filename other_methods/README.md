<!-- Index of other_methods/: the approaches we tried beside the main line, with their code and policies. -->
# Other methods we tried

None of these became the final policy. The report compares them with it (methods tried, Appendix A).
Their training curves and model cards are in [`logs/other_runs/`](../logs/other_runs).

| Folder | Method | What is here |
|---|---|---|
| `cat/` | Constraints as terminations (CaT): joint limits end episodes with a probability instead of costing reward | `code/`: the snapshot v13 was trained with (overview: `code/CAT_POLICY_OVERVIEW.txt`). `policy/`: v13, `model_2100`. `training_run/`: its parameters and metrics. |
| `off_policy/` | FastTD3 and FastSAC | `code/`: the snapshot of our from-scratch ablation (`xterra_loco/mjlab/rl/offpolicy.py`, `train.py --algo fasttd3\|fastsac`). `policies/`: the two fine-tunes of a sprint policy from the report. Those were trained with a later version of the code that is not in this repository. |
| `wide_actor_pruning/` | A wide, deep actor (`s3`), then 30, 50 and 70 % of its weights pruned | The four policies as TorchScript. Their training code is not in this repository. |

CaT v14 and the MoE student (one wider network that copied three experts, without a reward) were also
tested, but their weights are not in this repository. Their results are in
[`docs/raspberry_pi/`](../docs/raspberry_pi/README.md).

Each `code/` folder is self-contained. Run its scripts from inside that folder, with that folder
first on the path (`PYTHONPATH=.`), or Python imports the main `xterra_loco` instead.
To score a policy, run `scripts/scorecard_dhav1w.py <policy>` from the repository root; it reads the
`deploy.yaml` beside the policy.
