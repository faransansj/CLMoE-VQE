"""Check prepared task-order jobs without starting training or accessing the network."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def check(bundle, jobs_name, runtime=False):
    jobs = json.loads((bundle / jobs_name).read_text())
    errors = []
    setup = json.loads((bundle / "setup.json").read_text())
    for name, expected in setup["generated_sha256"].items():
        path = bundle / name
        if not path.is_file():
            errors.append(f"Missing bundle file: {path}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            errors.append(f"Bundle checksum mismatch: {path}")
    outputs = set()
    manifests = {}
    images = set()
    assets = set()
    for index, job in enumerate(jobs):
        output = job["output"]
        if output in outputs:
            errors.append(f"Duplicate output: {output}")
        outputs.add(output)
        if job["eval_split"] != "validation":
            errors.append(f"Job {index} is not development-only")
        if job.get("task_seed_mode") != "name":
            errors.append(f"Job {index} does not isolate task-name randomness")
        declared = Path(job["manifest"])
        path = declared if runtime else bundle / declared.name
        if path not in manifests:
            if not path.is_file():
                errors.append(f"Missing manifest: {path}")
                continue
            manifests[path] = json.loads(path.read_text())
        manifest = manifests[path]
        names = [task["name"] for task in manifest["tasks"]]
        if len(names) != len(set(names)):
            errors.append(f"Duplicate tasks: {path}")
        for task in manifest["tasks"]:
            for split in ("train", "validation"):
                if not task.get(split):
                    errors.append(f"Empty {split}: {path}:{task['name']}")
                if runtime:
                    images.update(Path(job["image_root"]) / row["image"] for row in task[split])
        assets.add(Path(job["assets"]))
        if runtime and Path(output).exists():
            errors.append(f"Output already exists; inspect before explicit resume: {output}")
    missing_assets = []
    missing_images = []
    if runtime:
        for root in assets:
            for name in ("model_base_capfilt_large.pth", "tokenizer/vocab.txt", "sources.json"):
                path = root / name
                if not path.is_file():
                    missing_assets.append(str(path))
        missing_images = [str(path) for path in sorted(images) if not path.is_file()]
        if missing_assets:
            errors.append(f"Missing model assets: {len(missing_assets)}")
        if missing_images:
            errors.append(f"Missing train/validation images: {len(missing_images)}")
    return {"ok": not errors, "mode": "runtime-files" if runtime else "bundle-structure",
            "jobs": len(jobs), "manifests": len(manifests), "unique_outputs": len(outputs),
            "jobs_sha256": hashlib.sha256((bundle / jobs_name).read_bytes()).hexdigest(),
            "checked_images": len(images), "missing_assets": missing_assets,
            "missing_images_count": len(missing_images), "missing_images_sample": missing_images[:10],
            "errors": errors,
            "limits": "Does not load checkpoint, decode images, verify GPU availability, or certify training. Run the smoke jobs before development."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--jobs", choices=("development_jobs.json", "smoke_jobs.json"),
                        default="development_jobs.json")
    parser.add_argument("--runtime", action="store_true", help="Check declared runtime paths and actual files")
    args = parser.parse_args()
    report = check(args.bundle, args.jobs, args.runtime)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
