# V4 server run

Use a worktree adjacent to the existing V3 and V2 server directories. The V3 run real01, historical R1 and OOF readers, M1 and M5 per-fold weights, feature JSONL, V1 protocol files, local mapping key, ConvNeXt checkpoint and authorised image directories are private prerequisites. None are distributed. Run only locally in an authorised environment. Never load untrusted pickles.

```bash
bash scripts/run_v4_all.sh
# Recompute statistics only after training
bash scripts/run_v4_statistics.sh
```

The scripts rely on v3.env and v4.env for paths, thread limits and permissions. Python 3.12, torch 2.7.1+cu126, pyarrow 27.0.0 and V3 dependencies. Main training code frozen at 2b7ef18. Use the same code and immutable inputs to resume a run. Use a fresh worktree when changing the configuration. Each worker locks a fold, retries failures, and skips the DONE marker. Granularity is one fold, reader and budget task. Interrupted tasks restart from the beginning of that task. Scan extraction resumes by patient blocks. Two GPU workers run the queue. Statistics verify SHA256 and counts and fail on missing tasks. Local logs are under results/v4/logs. No predictions, scan arrays or patient event files are included in Git.

Primary analysis uses five source-specified contrasts in configs/v4/plan.json locked before the main jobs. The horizon factorial, binary controllers, uncertainty and M1-only supplements are exploratory. The same centers informed V3. The code separates source fit, verify ranking, calibration, confirmation and held-out scoring. Freeze files are written before evaluating the test trees. There is no external validation cohort. The larger register does not constitute a verified 3000-patient endpoint-linked cache.
