# Data

ETTh1 and ETTh2 are hourly Electricity Transformer Temperature datasets from
https://github.com/zhouhaoyi/ETDataset, pinned to commit
`11ab373cf9c9f5be7698e219a5a170e1b1c8a930`.

| Snapshot | SHA256 |
|---|---|
| ETTh1.csv | f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066 |
| ETTh2.csv | a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b |

Both CSVs are present in this workspace. To restore missing files, run
`run_experiment.py --download` for ETTh1 or `run_etth2_experiment.py --download`
for ETTh2 in the experiment order documented in the [project guide](../README.md).
Downloads require curl. Both files are verified against the hashes above.
Each has 17,420 hours and features HUFL, HULL, MUFL, MULL, LUFL, LULL, OT.
The custom chronological split is 60/20/20, with train-only population-SD scaling.
History and forecast length are 96; a complete target window stays within its split,
while its observed context may cross the boundary. There are 10,261 train and 3,389
validation/test windows per dataset. Overlapping windows are not IID observations.
These custom splits are not directly comparable to standard ETT leaderboard scores.
Cite Zhou et al., Informer, AAAI 2021: https://arxiv.org/abs/2012.07436.
