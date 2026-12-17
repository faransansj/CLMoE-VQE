import hashlib
import json

from scripts.check_task_order_experiments import check


def bundle(tmp_path):
    manifest = tmp_path / "forward.json"
    manifest.write_text(json.dumps({"tasks": [{"name": "recognition", "train": [{"image": "missing.jpg"}],
                                              "validation": [{"image": "missing.jpg"}]}]}))
    jobs = [{"manifest": str(manifest), "assets": str(tmp_path / "assets"),
             "image_root": str(tmp_path / "images"), "output": str(tmp_path / "run"),
             "eval_split": "validation", "task_seed_mode": "name"}]
    job_path = tmp_path / "development_jobs.json"
    job_path.write_text(json.dumps(jobs))
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (manifest, job_path)}
    (tmp_path / "setup.json").write_text(json.dumps({"generated_sha256": hashes}))
    return manifest


def test_modified_manifest_fails_bundle_check(tmp_path):
    manifest = bundle(tmp_path)
    assert check(tmp_path, "development_jobs.json")["ok"]
    manifest.write_text(manifest.read_text() + "\n")
    result = check(tmp_path, "development_jobs.json")
    assert not result["ok"]
    assert any("checksum mismatch" in error for error in result["errors"])


def test_runtime_files_and_existing_output_are_not_certified(tmp_path):
    bundle(tmp_path)
    (tmp_path / "run").mkdir()
    result = check(tmp_path, "development_jobs.json", runtime=True)
    assert not result["ok"]
    assert result["missing_images_count"] == 1
    assert str(tmp_path / "assets" / "model_base_capfilt_large.pth") in result["missing_assets"]
    assert any("Output already exists" in error for error in result["errors"])
