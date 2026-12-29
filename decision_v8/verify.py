"""Validate the cache provenance, the precheck invariants and the export allowlist."""

import hashlib
import itertools
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("results/v8")
P = R / "private"
CONFIG = Path("configs/v8/protocol.json")
sites = ["enshi", "jingzhou", "shiyan", "wuda", "xiangyang"]
seeds = json.loads(CONFIG.read_text())["seeds"]
tables = {
    "by_center": 40,
    "by_seed": 15,
    "checks": 15,
    "contrasts": 8,
    "coverage": 5,
    "diagnostics": 5,
    "lag": 45,
    "rank_all": 5,
    "rank_paid_switch": 5,
    "trends": 50,
}


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs():
    v6 = Path(os.environ["R6"]) / "private"
    files = [
        CONFIG,
        Path(os.environ["DATA"]),
        Path("decision_v8/probe.py"),
        Path("decision_v6/model.py"),
        Path("decision_v6/replay.py"),
    ]
    files += [
        Path("../RSI_L_TSC_v4/results/v4/private") / f"scan{i}.npy"
        for i in range(0, 935, 40)
    ]
    files += [
        v6 / f"{site}_{seed}" / f"A1.{ext}"
        for site, seed, ext in itertools.product(sites, seeds, ["pt", "npz"])
    ]
    digest = hashlib.sha256("".join(map(sha, files)).encode()).hexdigest()
    stamp = P / "source.sha256"
    if stamp.exists():
        assert stamp.read_text().strip() == digest, (
            "The frozen source or probe changed. Preserve the old results and use a fresh tree."
        )
    else:
        stamp.write_text(digest + "\n")
    for site, seed in itertools.product(sites, seeds):
        p = P / f"{site}_{seed}.parquet"
        sig = p.with_suffix(".sha256")
        if sig.exists():
            assert p.exists() and sha(p) == sig.read_text().strip(), (
                "Private cache changed"
            )


def verify():
    inputs()
    data = {}
    for k, n in tables.items():
        t = pd.read_csv(R / (k + ".csv"))
        data[k] = t
        assert (
            len(t) == n
            and np.isfinite(t.select_dtypes("number")).all().all()
            and not t.isna().any().any()
        ), k
        assert not set(t.columns) & {
            "idx",
            "patient_id",
            "id",
            "path",
            "y",
            "p_after",
            "name",
        }
    a = data["checks"]
    assert a.groupby(["outer", "seed"]).ngroups == 15 and a.states.sum() == 15156
    assert a.switches.sum() == 6054 and a.two_paid.sum() == 2113
    cover = data["coverage"]
    assert (
        set(cover.site) == set(sites)
        and cover.n.sum() == 698
        and cover.switching_patients.sum() == 647
    )
    scan = json.loads((R / "scan.json").read_text())
    assert (
        scan["patients"] == 935
        and scan["frames"] == 112200
        and sum(scan["sizes"].values()) == 112200
    )
    assert (
        scan["within"] == scan["duplicate_pixels"] == 18 and scan["gapped_points"] == 0
    )
    assert json.loads((R / "history.json").read_text())["v7_decision"] == "INCONCLUSIVE"
    from .stats import classify

    decision = (R / "decision").read_text().strip()
    assert decision == classify(data["contrasts"], cover.switching_patients.min())
    u = data["contrasts"]
    d = data["diagnostics"]
    for r in u.itertuples():
        assert np.isclose(
            r.gain, (d[r.target + "_" + r.reference] - d[r.target + "_shared"]).mean()
        )
    assert ((u.holm >= u.p - 1e-12) & (u.holm <= 1)).all()
    for site, seed in itertools.product(sites, seeds):
        p = P / f"{site}_{seed}.parquet"
        p.with_suffix(".sha256").write_text(sha(p) + "\n")
    print("Precheck integrity verified.", decision)


def export():
    verify()
    files = [R / (k + ".csv") for k in tables] + [
        R / "history.json",
        R / "scan.json",
        R / "decision",
        CONFIG,
        CONFIG.with_name("freeze.sha256"),
        CONFIG.with_name("environment.json"),
    ]
    files += list(Path("reports/v8").glob("*.md")) + list(
        Path("theory/v8").glob("*.md")
    )
    files += [
        Path(f"figures/v8/{name}.{ext}")
        for name in ["feedback", "prediction"]
        for ext in ["png", "svg", "pdf"]
    ]
    assert all(any(p.name.startswith(f"{i:02d}_") for p in files) for i in range(7))
    manifest = R / "manifest.json"
    manifest.write_text(json.dumps({str(p): sha(p) for p in files}, indent=2))
    with zipfile.ZipFile(R / "v8_aggregate.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in files + [manifest]:
            z.write(p)
    with zipfile.ZipFile(R / "v8_aggregate.zip") as z:
        assert z.testzip() is None
        for k, v in json.loads(z.read(str(manifest))).items():
            assert hashlib.sha256(z.read(k)).hexdigest() == v
        print(len(files), "files verified plus manifest")


if __name__ == "__main__":
    {"inputs": inputs, "verify": verify, "export": export}[sys.argv[1]]()
