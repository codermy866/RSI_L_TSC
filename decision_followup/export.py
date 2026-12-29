"""Allowlisted release, including integrity checks for aggregation and matched controls."""

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np

from decision_v7.study import holm

from .plots import D, R, plot, read

FILES = {
    "allocation": 10,
    "centering": 6,
    "confirm_centers": 305,
    "confirm_effects": 61,
    "coverage": 5,
    "folds": 15,
    "panels": 192,
    "policies": 120,
    "primary": 13,
    "rank_centers": 60,
    "rank_replication": 4,
    "reader_terms": 12,
    "seeds": 117,
    "transitions": 48,
    "verify_centers": 150,
    "verify_effects": 30,
    "visibility": 15,
}
docs = Path("reports/v8_followup")
conf = Path("configs/v8_followup")


def check():
    data = {}
    for k, n in FILES.items():
        x = read(k)
        assert len(x) == n and not x.isna().any().any(), k
        assert np.isfinite(x.select_dtypes("number")).all().all()
        assert set(x.columns).isdisjoint(
            {
                "idx",
                "id",
                "patient_id",
                "y",
                "label",
                "path",
                "p_after",
                "prediction",
                "image",
            }
        )
        for col in ["patients", "n"]:
            if col in x:
                assert min(x[col]) >= 5
        data[k] = x
    for k in ["primary", "rank_replication"]:
        a = data[k]
        np.testing.assert_allclose(holm(a.p), a.holm, atol=1e-11)
        assert ((a.low <= a.estimate) & (a.high >= a.estimate)).all()
    a = data["rank_replication"]
    assert not ((a.estimate >= 0.0025) & (a.holm < 0.05) & (a.positive >= 4)).all()
    assert a.n.eq(226).all() and a.states.eq(15516).all()
    p = data["primary"].set_index("metric")
    h = data["confirm_effects"].set_index("metric")
    assert np.isclose(
        p.loc["gate_component", "estimate"] + p.loc["rank_component", "estimate"],
        p.loc["F-B", "estimate"],
    )
    assert (
        data["visibility"].masked_states.sum() == 15264
        and data["visibility"].action_mismatches.eq(0).all()
    )
    for phase in ["confirm", "verify"]:
        z = data[phase + "_centers"]
        for name, rows in z.groupby("metric"):
            if name in p.index:
                assert len(rows) == 5 and np.isclose(
                    rows.estimate.mean(), p.loc[name, "estimate"]
                )
    for name in ["confirm", "replication"]:
        z = data["allocation"].query("role==@name").set_index("metric").estimate
        assert np.isclose(z.vs_matched + z.allocation, z.vs_colpo)
    v = data["policies"].set_index(["site", "policy"])
    for site in v.index.levels[0]:
        z = v.loc[site]
        for k in ["Fc", "F"]:
            cols = ["oct", "colpo", "pay", "cost", "switch"]
            np.testing.assert_allclose(
                z.loc[k, cols], z.loc["matched_" + k, cols], atol=1e-10
            )
        np.testing.assert_allclose(
            z.utility - z.loc["B", "utility"], z.benefit - z.harm, atol=1e-10
        )
        np.testing.assert_allclose(z.cost, 0.025 * z.pay, atol=1e-10)
    t = data["transitions"]
    assert t.groupby(["role", "site"]).freq.sum().sub(1).abs().max() < 1e-10
    assert np.isclose(
        t.query("role=='confirm' and site=='macro'").contribution.sum(),
        h.loc["F-B", "estimate"],
    )
    assert (
        data["folds"].groupby(["outer", "seed"]).ngroups == 15
        and data["folds"].gpu.nunique() == 2
    )
    assert data["coverage"].confirm.sum() == 708
    t = data["reader_terms"]
    np.testing.assert_allclose(t.direction - t.curvature, t.gross, atol=1e-10)
    np.testing.assert_allclose(t.gross - 0.025, t.net, atol=1e-10)
    summary = json.loads((R / "audit.json").read_text())
    assert (
        not summary["new_intercept_supported"] and summary["prior_v8"] == "INCONCLUSIVE"
    )
    assert summary["variance_error_max"] < 1e-12 and summary["source_only"]
    print(
        "15 original fits, 15 replication folds, 13 primary and 4 follow-up comparisons verified."
    )


def export():
    check()
    plot()
    sink = docs / "tables"
    sink.mkdir(parents=True, exist_ok=True)
    for k in FILES:
        shutil.copyfile(R / (k + ".csv"), sink / (k + ".csv"))
    files = [R / (k + ".csv") for k in FILES] + [R / "audit.json"]
    files.extend(
        [
            D / (name + "." + ext)
            for name in ["sampling", "centers", "effects"]
            for ext in ["pdf", "png"]
        ]
    )
    files.extend(
        [
            docs / name
            for name in ["FINAL_REPORT.md", "METHOD.md", "AUDIT.md", "REPRODUCE.md"]
        ]
    )
    files.extend(
        [
            conf / name
            for name in [
                "protocol.json",
                "freeze.sha256",
                "replication.json",
                "replication.sha256",
                "replication_erratum.md",
            ]
        ]
    )
    assert all(p.is_file() and not p.is_symlink() and p.stat().st_size for p in files)
    manifest = R / "manifest.json"
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    manifest.write_text(json.dumps(hashes, indent=2))
    archive = R / "v8_followup_aggregate.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files + [manifest]:
            z.write(p)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist()) == len(hashes) + 1
        for name, h in hashes.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == h
    print(archive, len(files) + 1, "files verified.")


if __name__ == "__main__":
    export()
