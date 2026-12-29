import csv
import hashlib
import hmac
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

R = Path("results/v8")


def inspect(path):
    with Image.open(path) as im:
        keys = tuple(sorted(set(im.getexif()) & {271, 272, 282, 283, 270}))
        return hashlib.sha256(im.tobytes()).digest(), keys, im.size


def run():
    from decision_v3.data import load
    from decision_v6.audit import scan

    c, _, _ = load("enshi", 17)
    key = Path("../RSI_L_TSC/research/data/real/patient_id.key").read_bytes()
    root = Path("/data2/5Center_datas/5centers_multi")
    mp = {}
    for split in ["train", "test"]:
        with (root / (split + "_labels.csv")).open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                k = hmac.new(key, r["ID"].encode(), "sha256").hexdigest()
                if k in mp:
                    assert mp[k] == root / split / "oct" / r["OCT"]
                mp[k] = root / split / "oct" / r["OCT"]
    z = scan()[:, :, :, :32]
    z = z / np.linalg.norm(z, axis=3, keepdims=True).clip(1e-6)
    assert np.isfinite(z).all() and np.max(abs(c.evidence[:, 8:] - z[:, :, 4])) < 2e-5
    seen = set()
    within = 0
    meta = Counter()
    sizes = Counter()
    gaps = 0
    extra = Counter()
    with ThreadPoolExecutor(6) as pool:
        for i, k in enumerate(c.ids):
            paths = {}
            for p in mp[k].iterdir():
                m = re.search(r"_C(\d+)_.*?(\d+)$", p.stem, re.IGNORECASE)
                if not m:
                    extra[p.suffix] += 1
                    continue
                h = int(m[1]), int(m[2])
                assert h not in paths
                paths[h] = p
            assert sorted({u for u, v in paths}) == list(range(1, 13))
            out = list(pool.map(inspect, [paths[t] for t in sorted(paths)]))
            for j in range(12):
                nums = sorted(v for u, v in paths if u == j + 1)
                assert len(nums) == 10
                gaps += int(not np.all(np.diff(nums) == 1))
                within += 10 - len({t[0] for t in out[j * 10 : j * 10 + 10]})
            for sha, keys, size in out:
                seen.add(sha)
                meta[str(keys)] += 1
                sizes[str(size)] += 1
            if i % 50 == 0:
                print(i, flush=True)
    print("verified", len(c.ids))
    (R / "scan.json").write_text(
        json.dumps(
            {
                "patients": len(c.ids),
                "frames": 112200,
                "duplicate_pixels": 112200 - len(seen),
                "within": within,
                "gapped_points": gaps,
                "metadata": meta,
                "sizes": sizes,
                "unmatched": sum(extra.values()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    run()
