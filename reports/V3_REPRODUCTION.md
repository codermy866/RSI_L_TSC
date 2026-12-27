# Historical replication

The reference is the frozen R1, B=4 run. Run python -m decision_v4.audit in the environment described in REPRODUCE.md. This is a record-level reproduction, with additional fresh M6 fixed-plan inference. The script verifies each evaluation digest, identifier set and label mapping, recomputes deterministic weighted log loss and utility, checks the stored loss and acquisition cost identity for sampled trajectories and compares macro utility against V3 with tolerance 1e-9. Sampled endpoints are not rescored from averaged probabilities. All checks passed. See results/v3_reproduction.csv for method, seed, center, protocol and mean utility.

|Policy|Utility|
|---|---:|
|Clinical Only|−1.09955|
|HPV First|−1.24950|
|Clinical First|−1.25280|
|BestStatic|−1.15523|
|Population|−1.23539|
|M0|−1.33667|
|M1|−1.26462|
|M2|−1.28883|
|M3|−1.23795|
|M4|−1.31216|
|M5|−1.26934|
|M6|−1.27368|
|M6_pair|−1.27263|
|M6_fixed|−1.25269|
|M1 Frozen / LongKL / Full|−1.29271 / −1.25648 / −1.29271|
|M5 Frozen / LongKL / Full|−1.29351 / −1.25168 / −1.29351|

In all 15 folds and both budget protocols the rerun exactly recovered every action of M6_fixed. The matched alternative recomputes the second action after feedback. Original and matched contrasts are retained separately. No original experiment was rewritten.
