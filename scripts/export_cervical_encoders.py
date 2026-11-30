"""Re-encode the archived OCT point slots with frozen visual backbones."""
import argparse
from collections import Counter, defaultdict
import hashlib
import hmac
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from torchvision.models import convnext_tiny

from scripts.export_cervical_evidence import ImageViews, five_center, outside_center

ROOT = Path("research/data/real")
OUTPUT = ROOT / "encoder_ablation"
MODES = ("oct_text", "oct_colpo_text")
PHASES = ("development", "external")
ARMS = ("convnext224", "dinov2", "clip")
SIZE = 224
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class Views224(ImageViews):
    @staticmethod
    def decode(path, middle):
        with Image.open(path) as image:
            if middle:
                image.seek((getattr(image, "n_frames", 1) - 1) // 2)
            pixels = image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
            return torch.from_numpy(np.asarray(pixels).copy()).permute(2, 0, 1)

    def __getitem__(self, index):
        image, status = super().__getitem__(index)
        if status == 0:
            image = torch.zeros((3, SIZE, SIZE), dtype=torch.uint8)
        return image, status


def cohort_paths():
    key = (ROOT / "patient_id.key").read_bytes()
    base = Path("/data2/5Center_datas")
    cohorts = (five_center(base, "development", defaultdict(Counter)),
               five_center(base, "five-external", defaultdict(Counter)),
               outside_center(Path("/data2/10center_datas"), defaultdict(Counter)))
    index = {}
    for cases in cohorts:
        for center, identifier, _, _, _, units in cases:
            patient = hmac.new(key, identifier.encode(), hashlib.sha256).hexdigest()
            if patient in index:
                raise ValueError("Repeated scan join key.")
            index[patient] = center, units
    datasets = {}
    for phase in PHASES:
        for mode in MODES:
            source = ROOT / "pathology" / f"{phase}_{mode}.jsonl"
            with source.open(encoding="utf-8") as file:
                rows = [json.loads(line) for line in file]
            datasets[phase, mode] = rows
            for row in rows:
                center, original = index[row["patient_id"]]
                if center != row["center"] or not set(oct_keys(row)) <= original.keys():
                    raise ValueError("The original OCT acquisition slots did not match.")
    paths = list(dict.fromkeys(
        index[row["patient_id"]][1][slot]
        for rows in datasets.values() for row in rows for slot in oct_keys(row)
    ))
    return datasets, index, paths


def oct_keys(row):
    return [slot for slot in row["evidence"] if slot.startswith("oct_")]


def load_encoder(arm, device):
    if arm == "convnext224":
        path = ROOT / "convnext_tiny-983f1562.pth"
        model = convnext_tiny()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        model.eval().to(device)

        def forward(batch):
            return model.classifier[0](model.avgpool(model.features(batch))).flatten(1)

        return forward, 768, IMAGE_MEAN, IMAGE_STD, path
    if arm == "dinov2":
        path = OUTPUT / "weights/dinov2_vits14.pth"
        model = torch.hub.load("upstream/DINOv2", "dinov2_vits14", source="local", pretrained=False)
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        model.eval().to(device)
        return model, 384, IMAGE_MEAN, IMAGE_STD, path
    path = OUTPUT / "weights/clip_vitb16.pt"
    sys.path.insert(0, str(Path("upstream/CLIP").resolve()))
    import clip
    model, _ = clip.load(str(path), device=device, jit=False)
    model.eval()
    return model.encode_image, 512, CLIP_MEAN, CLIP_STD, path


@torch.inference_mode()
def encode(arms, paths, device, workers, batch_size):
    encoders = []
    for arm in arms:
        forward, dimension, mean, std, path = load_encoder(arm, device)
        generator = np.random.default_rng(731)
        projection = torch.tensor(generator.normal(0, 1 / np.sqrt(32), (dimension, 32)),
                                  device=device, dtype=torch.float32)
        mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        std = torch.tensor(std, device=device).view(1, 3, 1, 1)
        with path.open("rb") as file:
            digest = sha256_file(file)
        encoders.append((arm, forward, projection, mean, std, digest))
    loader = DataLoader(Views224(paths), batch_size=batch_size, num_workers=workers, pin_memory=True)
    output = {arm: np.empty((len(paths), 32), dtype=np.float32) for arm in arms}
    count = 0
    for batch, validity in loader:
        if (validity == 0).any():
            raise ValueError("An OCT point that was available in the original benchmark could not be decoded.")
        batch = batch.to(device, dtype=torch.float32, non_blocking=True) / 255
        for arm, forward, projection, mean, std, _ in encoders:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                features = forward((batch - mean) / std)
            projected = torch.nn.functional.normalize(features.float() @ projection).cpu().numpy()
            if not np.isfinite(projected).all():
                raise ValueError(f"Nonfinite features from {arm}.")
            output[arm][count:count + len(batch)] = projected
        count += len(batch)
        if count % (batch_size * 20) == 0 or count == len(paths):
            print(f"{'+'.join(arms)} {count}/{len(paths)} OCT images", flush=True)
    return output, {arm: digest for arm, _, _, _, _, digest in encoders}


def sha256_file(file):
    digest = hashlib.sha256()
    for chunk in iter(lambda: file.read(1 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", required=True, choices=ARMS)
    parser.add_argument("--device", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    datasets, index, paths = cohort_paths()
    print(f"Resolved {len(paths)} OCT inputs with matched slots", flush=True)
    embeddings, digests = encode(args.arms, paths, args.device, args.workers, args.batch_size)
    offsets = {p: i for i, p in enumerate(paths)}
    for arm, features in embeddings.items():
        directory = OUTPUT / arm
        directory.mkdir(parents=True, exist_ok=True)
        for (phase, mode), rows in datasets.items():
            target = directory / f"{phase}_{mode}.jsonl"
            temporary = target.with_suffix(".tmp")
            with temporary.open("w", encoding="utf-8") as file:
                for original in rows:
                    row = {**original, "evidence": dict(original["evidence"])}
                    sources = index[row["patient_id"]][1]
                    for slot in oct_keys(row):
                        row["evidence"][slot] = [round(float(x), 6) for x in features[offsets[sources[slot]]]]
                    file.write(json.dumps(row, separators=(",", ":")) + "\n")
            temporary.replace(target)
        (directory / "features.json").write_text(json.dumps({
            "encoder": arm, "weights_sha256": digests[arm], "oct_images": len(paths),
            "input_size": SIZE, "output_dim": 32, "sources": {f"{p}_{m}": len(r) for (p, m), r in datasets.items()},
        }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
