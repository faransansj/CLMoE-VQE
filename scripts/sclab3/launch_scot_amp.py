"""Launch fresh, instrumented SCoT causal probes or evidence-gated AMP smokes.

The handoff must authenticate SHA256SUMS externally before executing this file.
No existing run, source preparation, or launcher is modified.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

BASE_PATH = Path("/home/user/midori/src/tools/scot-smoke-upload-lzk64u/launch_scot_smoke.py")
BASE_SHA256 = "2b82c92182bed324b47bc55beade76b32cd71e932f732628f0b6bf866a58f832"
PAYLOAD_FILES = {"launch_scot_amp.py", "status_scot_amp.py", "scot_amp_audit.py", "0003-amp-update.patch"}
VARIANTS = ("public", "paper")
PROBE_CONDITION = "original-instrumented; four AMP attempts only, not native smoke completion"
FIXED_CONDITION = "public/paper+AMP-execution-correction; not unchanged author reproduction"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def load_base():
    require(BASE_PATH.is_file() and not BASE_PATH.is_symlink()
            and digest_file(BASE_PATH) == BASE_SHA256, "Trusted base launcher missing or changed")
    spec = importlib.util.spec_from_file_location("authenticated_scot_smoke_launcher", str(BASE_PATH))
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def authenticate_payload(payload):
    require(payload.is_dir(), "AMP payload directory missing")
    require({p.name for p in payload.iterdir()} == PAYLOAD_FILES | {"SHA256SUMS"},
            "Unexpected AMP payload contents")
    sums = payload / "SHA256SUMS"
    require(sums.is_file() and not sums.is_symlink(), "Missing regular AMP SHA256SUMS")
    hashes = {}
    for line in sums.read_text(encoding="ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *]([^/\\]+)", line)
        require(match is not None, "Malformed AMP payload checksum")
        checksum, name = match.groups()
        require(name in PAYLOAD_FILES and name not in hashes, "Unexpected or duplicate AMP payload entry")
        path = payload / name
        require(path.is_file() and not path.is_symlink() and digest_file(path) == checksum,
                "AMP payload changed: " + name)
        hashes[name] = checksum
    require(set(hashes) == PAYLOAD_FILES, "Incomplete AMP payload manifest")
    require(digest_file(Path(__file__)) == hashes["launch_scot_amp.py"],
            "Executed launcher differs from authenticated payload")
    hashes["SHA256SUMS"] = digest_file(sums)
    return hashes


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def probe_evidence(probe, preparation, hashes, base):
    """Refuse speculative correction: require completed causal evidence in both variants."""
    record = read_json(probe / "pair.json")
    require(record.get("kind") == "SCoT-dual-amp-probe" and record.get("state") == "launched"
            and record.get("execution_condition") == PROBE_CONDITION,
            "Expected a fully launched original-instrumented probe pair")
    require(Path(record["preparation"]).resolve() == preparation
            and record.get("preparation_manifest_sha256") == digest_file(preparation / "manifest.json")
            and record.get("tasks") == base.TASKS and set(record["variants"]) == set(VARIANTS),
            "Probe preparation/tasks/variants differ")
    require(record.get("amp_payload_sha256", {}).get("scot_amp_audit.py") == hashes["scot_amp_audit.py"],
            "Probe auditor differs from this payload")
    preparation_record = read_json(preparation / "manifest.json")
    evidence = {}
    for variant in VARIANTS:
        run = Path(record["variants"][variant]["run"])
        require(run.resolve() == (probe / variant).resolve(), "Probe run escapes pair")
        require((run / "exit_code").read_text().strip() == "0" and (run / "finished_at").is_file(),
                variant + ": probe has not exited successfully")
        summary = read_json(run / "amp-audit-summary.json")
        require(summary.get("kind") == "SCoT-AMP-audit" and summary.get("probe_only") is True
                and summary.get("native_completed") is False and summary.get("error") is None
                and summary.get("stop_reason") == "max_amp_steps"
                and summary.get("amp_attempts") == 4 and summary.get("skipped_steps", 0) > 0
                and summary.get("nonfinite_gradient_attempts", 0) > 0
                and summary.get("scaler_instances", 0) >= 2,
                variant + ": insufficient causal probe summary: " + json.dumps(summary, sort_keys=True))
        events = [json.loads(line) for line in (run / "amp-step-audit.jsonl").read_text().splitlines()]
        causal = causal_events(events)
        require(causal["confirmed"] and causal["amp_updates"] == 4,
                variant + ": no observed overflow/skip/scale-reduction followed by scaler reset: "
                + json.dumps(causal, sort_keys=True))
        attempts = [event for event in events if event.get("event") == "amp_attempt"]
        require(summary["scaler_instances"] == causal["scaler_creations"]
                and summary["optimizer_steps"] == sum(event.get("optimizer_steps", 0) for event in attempts)
                and summary["skipped_steps"] == sum(event.get("skipped") is True for event in attempts)
                and summary["nonfinite_gradient_attempts"] == sum(event.get("found_inf", 0) > 0 for event in attempts),
                variant + ": summary/event counters disagree")
        manifest = read_json(run / "manifest.json")
        require(manifest.get("execution_condition") == PROBE_CONDITION
                and manifest.get("audit_runner_sha256") == hashes["scot_amp_audit.py"]
                and manifest.get("patch_sha256") == preparation_record["variants"][variant]["patch_sha256"]
                and digest_file(run / "scot_amp_audit.py") == hashes["scot_amp_audit.py"]
                and read_json(run / "amp-audit-config.json") == {"max_amp_steps": 4},
                variant + ": probe was not original instrumented execution")
        evidence[variant] = dict(summary=summary, causal=causal,
            summary_sha256=digest_file(run / "amp-audit-summary.json"),
            events_sha256=digest_file(run / "amp-step-audit.jsonl"),
            manifest_sha256=digest_file(run / "manifest.json"))
    return dict(pair=str(probe), pair_sha256=digest_file(probe / "pair.json"), variants=evidence)


def causal_events(events):
    # Field names are shared with scot_amp_audit.py; no scale is forced by this launcher.
    creations = [event for event in events if event.get("event") == "scaler_created"]
    updates = [event for event in events if event.get("event") == "amp_attempt"]
    matched = []
    for previous, following in zip(creations, creations[1:]):
        initial = previous.get("initial_scale")
        if not isinstance(initial, (int, float)) or initial <= 0 or following.get("initial_scale") != initial:
            continue
        between = events[events.index(previous) + 1:events.index(following)]
        skips = [event for event in between if event.get("event") == "amp_attempt"
                 and event.get("scaler_id") == previous.get("scaler_id")
                 and event.get("optimizer_called") is False and event.get("skipped") is True
                 and event.get("found_inf", 0) > 0
                 and event.get("scale_after", initial) < event.get("scale_before", 0)
                 and event.get("scale_after", initial) < following["initial_scale"]]
        if skips:
            matched.append(dict(previous_scaler=previous["scaler_id"], next_scaler=following["scaler_id"],
                                initial_scale=initial, skipped_update=skips[-1]))
    return dict(confirmed=bool(matched), scaler_creations=len(creations), amp_updates=len(updates), resets=matched)


def prepare_run(base, run, variant, preparation, prepared, model, runtime, gpu, port,
                base_env, payload, hashes, mode):
    run.mkdir()
    (run / "snap").mkdir()
    shutil.copyfile(preparation / "source.tar", run / "source.tar")
    shutil.copyfile(BASE_PATH, run / "launch_scot_smoke.py")
    shutil.copyfile(payload / "launch_scot_amp.py", run / "launch_scot_amp.py")
    shutil.copyfile(payload / "SHA256SUMS", run / "amp-payload-SHA256SUMS")
    code = run / "code"
    base.extract_source(run / "source.tar", code)
    patches = list(prepared["variants"][variant]["patches"])
    if mode == "fixed-smoke":
        patches.append("0003-amp-update.patch")
    patch_hashes = {}
    for name in patches:
        source = payload / name if name == "0003-amp-update.patch" else preparation / "payload" / name
        shutil.copyfile(source, run / name)
        patch_hashes[name] = digest_file(run / name)
        base.run_logged(["git", "apply", "--check", str(run / name)], run, base_env, name + ".check")
        base.run_logged(["git", "apply", str(run / name)], run, base_env, name + ".apply")
    source_hashes = {str(path.relative_to(code)): digest_file(path)
                     for path in sorted(code.rglob("*")) if path.is_file()}
    (code / "models").mkdir(exist_ok=True)
    (code / "models/t5-base").symlink_to(model, target_is_directory=True)
    (code / "datasets").symlink_to(base.DATASETS, target_is_directory=True)
    environment = dict(base_env, CUDA_VISIBLE_DEVICES=str(gpu[0]),
        PYTHONPATH=str(code) + os.pathsep + str(code / "VL-T5/src"), HF_HOME=str(run / "runtime-cache"),
        TRANSFORMERS_CACHE=str(run / "runtime-cache/transformers"), WANDB_DIR=str(run),
        MPLCONFIGDIR=str(run / "runtime-cache/matplotlib"), XDG_CACHE_HOME=str(run / "runtime-cache/xdg"))
    flags = base.smoke_flags(run)
    prefix = [str(runtime), "-m", "torch.distributed.run", "--nproc_per_node=1",
              "--master_addr=127.0.0.1", "--master_port=" + str(port)]
    runner = run / "scot_amp_audit.py"
    shutil.copyfile(payload / runner.name, runner)
    base.save_json(run / "amp-audit-config.json", {"max_amp_steps": 4 if mode == "original-probe" else None})
    argv = prefix + [str(runner)] + flags
    native_argv = prefix + ["-m", "vqacl_tv"] + flags
    # Re-export only the same controlled settings as the base launcher, preserving other inherited settings.
    keys = ("PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE", "PYTHONPATH", "TRANSFORMERS_OFFLINE",
        "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "WANDB_MODE",
        "TOKENIZERS_PARALLELISM", "PYTORCH_CUDA_ALLOC_CONF", "CUDA_VISIBLE_DEVICES", "HF_HOME",
        "TRANSFORMERS_CACHE", "WANDB_DIR", "MPLCONFIGDIR", "XDG_CACHE_HOME", "PATH", "LD_LIBRARY_PATH")
    overrides = {key: environment[key] for key in keys if key in environment}
    removed = sorted(set(os.environ) - set(environment))
    condition = PROBE_CONDITION if mode == "original-probe" else FIXED_CONDITION
    manifest = dict(kind="SCoT-AMP-probe" if mode == "original-probe" else "SCoT-smoke",
        label=variant + ": " + condition, execution_condition=condition, variant=variant,
        preparation=str(preparation), revision=base.REVISION, runtime=str(runtime), tasks=base.TASKS,
        runtime_versions={key: prepared["runtime"][key] for key in ("python", "torch", "transformers")},
        argv=argv, native_train_argv=native_argv, argv_sha256=digest_json(argv),
        native_train_argv_sha256=digest_json(native_argv), cwd=str(code), environment=overrides,
        environment_overrides=overrides, environment_unset=removed, environment_sha256=digest_json(environment),
        datasets=str(base.DATASETS.resolve()), model=prepared["model"], payload_sha256=prepared["payload_sha256"],
        amp_payload_sha256=hashes, source_archive_sha256=prepared["source_archive_sha256"],
        patch_sha256=patch_hashes, source_files_sha256=source_hashes, base_launcher_sha256=BASE_SHA256,
        launcher_sha256=hashes["launch_scot_amp.py"], audit_runner_sha256=hashes[runner.name],
        audit_config_sha256=digest_file(run / "amp-audit-config.json"),
        gpu_index=gpu[0], gpu_uuid=gpu[1], port=port, seed="native parse_args default 66666; no extra seed flags",
        smoke_overrides=dict(epochs=1, train_topk=160, valid_topk=100),
        probe_boundary="after fourth GradScaler.update; caller scheduler/zero_grad may not execute; not first-task completion"
                       if mode == "original-probe" else None)
    base.save_json(run / "manifest.json", manifest)
    (run / "gpu.txt").write_text("index={}\nuuid={}\n".format(*gpu))
    base.run_logged([str(runtime), "-c", base.PREFLIGHT] + flags, run,
                    dict(environment, CUDA_VISIBLE_DEVICES=""), "native-preflight")
    manifest["native_preflight_sha256"] = {name: digest_file(run / name) for name in
        ("preflight-model-config.json", "parsed-args.json", "runtime-packages.json",
         "native-preflight.stdout.log", "native-preflight.stderr.log")}
    command = "#!/usr/bin/env bash\nset -euo pipefail\nRUN=" + shlex.quote(str(run)) + "\n"
    command += "trap 'rc=$?; printf \"%s\\n\" \"$rc\" > \"$RUN/exit_code\"; date -Is > \"$RUN/finished_at\"' EXIT\n"
    command += "date -Is > \"$RUN/started_at\"\ncd " + shlex.quote(str(code)) + "\n"
    for key in removed:
        command += "unset " + shlex.quote(key) + "\n"
    for key, value in overrides.items():
        command += "export " + key + "=" + shlex.quote(value) + "\n"
    command += " ".join(shlex.quote(value) for value in argv) + "\n"
    (run / "cmd.sh").write_text(command)
    manifest["command_sha256"] = digest_file(run / "cmd.sh")
    base.save_json(run / "manifest.json", manifest)
    return environment


def launch(preparation, payload, mode, probe=None):
    hashes = authenticate_payload(payload)
    base = load_base()
    require(base.RUNS.is_dir() and base.RUNS.resolve() == Path("/data/midori/runs")
            and os.access(str(base.RUNS), os.W_OK), "Runs must be writable /data/midori/runs")
    environment = base.clean_environment()
    prepared, model, runtime = base.validate_preparation(preparation, environment)
    evidence = probe_evidence(probe, preparation, hashes, base) if mode == "fixed-smoke" else None
    previous_bytecode = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        selector = base.load_selector()
    finally:
        sys.dont_write_bytecode = previous_bytecode
    initial_inventory = base.gpu_inventory()
    try:
        selected = base.select_pair(selector, initial_inventory)
    except SystemExit:
        print("NO_FREE_GPU_PAIR", file=sys.stderr, flush=True)
        raise
    weights = sum(path.stat().st_size for path in model.rglob("*")
                  if path.is_file() and path.suffix in (".bin", ".safetensors"))
    require(weights > 0, "No exported model weights")
    checkpoints = 2 if mode == "original-probe" else 22
    required = 2 * checkpoints * (2 * weights) + 4 * 1024**3
    free = shutil.disk_usage(base.RUNS).free
    require(free >= required, "Insufficient disk: free={} required={}".format(free, required))
    prefix = "scot-dual-amp-probe-" if mode == "original-probe" else "scot-dual-amp-smoke-"
    pair = Path(tempfile.mkdtemp(prefix=prefix + datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=str(base.RUNS)))
    record = dict(kind="SCoT-dual-amp-probe" if mode == "original-probe" else "SCoT-dual-smoke",
        mode=mode, execution_condition=PROBE_CONDITION if mode == "original-probe" else FIXED_CONDITION,
        preparation=str(preparation), runtime=str(runtime), tasks=base.TASKS,
        started_at=datetime.now(timezone.utc).isoformat(), state="preparing", variants={},
        disk_budget=dict(free_bytes=free, required_bytes=required, checkpoints_per_variant=checkpoints,
                         checkpoint_budget_bytes=2 * weights, reservation="budget check only; no filesystem reservation"),
        preparation_manifest_sha256=digest_file(preparation / "manifest.json"),
        payload_manifest_sha256=base.PAYLOAD_MANIFEST_SHA256, amp_payload_sha256=hashes,
        base_launcher_sha256=BASE_SHA256, probe_evidence=evidence)
    for variant, gpu in zip(VARIANTS, selected):
        record["variants"][variant] = dict(run=str(pair / variant), gpu_index=gpu[0], gpu_uuid=gpu[1], state="preparing")
    base.save_json(pair / "pair.json", record)
    base.save_json(pair / "initial-gpu-inventory.json", dict(zip(("gpu_csv", "app_csv"), initial_inventory)))
    processes = []
    try:
        ports = base.available_ports()
        environments = {}
        for (variant, gpu), port in zip(zip(VARIANTS, selected), ports):
            environments[variant] = prepare_run(base, pair / variant, variant, preparation, prepared,
                model, runtime, gpu, port, environment, payload, hashes, mode)
            record["variants"][variant]["state"] = "prepared"
            base.save_json(pair / "pair.json", record)
        require(shutil.disk_usage(base.RUNS).free >= required, "Disk budget no longer available after preflight")
        inventory = base.gpu_inventory()
        base.save_json(pair / "prelaunch-gpu-inventory.json", dict(zip(("gpu_csv", "app_csv"), inventory)))
        require(base.select_pair(selector, inventory) == selected, "Free GPU pair changed during CPU preflight")
        for port in ports:
            base.check_port(port)
        record["state"] = "launching"
        base.save_json(pair / "pair.json", record)
        for (variant, gpu), port in zip(zip(VARIANTS, selected), ports):
            for previous, process in processes:
                require(process.poll() is None and not (pair / previous / "exit_code").exists(),
                        "Prior launch already exited; refusing another launch")
            run = pair / variant
            gpu_csv, app_csv = base.gpu_inventory()
            row = "\n".join(line for line in gpu_csv.splitlines() if int(line.split(",")[0].strip()) == gpu[0])
            if selector(row, app_csv) != gpu:
                print("NO_FREE_GPU: pending device became occupied", file=sys.stderr, flush=True)
                raise SystemExit(2)
            base.save_json(run / "launch-gpu-inventory.json", dict(gpu_csv=gpu_csv, app_csv=app_csv))
            base.check_port(port)
            record["variants"][variant]["state"] = "launching"
            base.save_json(pair / "pair.json", record)
            for previous, process in processes:
                require(process.poll() is None and not (pair / previous / "exit_code").exists(),
                        "Prior launch exited before the next spawn")
            with (run / "run.log").open("xb") as stream:
                process = subprocess.Popen(["setsid", "nohup", "bash", str(run / "cmd.sh")],
                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                    cwd=str(run), env=environments[variant])
            processes.append((variant, process))
            record["variants"][variant].update(pid=process.pid, state="launched")
            base.save_json(pair / "pair.json", record)
            (run / "pid").write_text(str(process.pid) + "\n")
            deadline = time.monotonic() + 10
            while not (run / "started_at").exists():
                require(process.poll() is None, "Launch shell exited before acknowledgement")
                require(time.monotonic() < deadline, "Launch shell did not acknowledge startup")
                time.sleep(0.05)
            require(process.poll() is None and not (run / "exit_code").exists(),
                    "Launch exited during shell acknowledgement")
        record["state"] = "launched"
        base.save_json(pair / "pair.json", record)
    except BaseException as error:
        record.update(state="launch_failed", error_type=type(error).__name__, error=str(error),
                      traceback=traceback.format_exc(), failed_at=datetime.now(timezone.utc).isoformat())
        for item in record["variants"].values():
            if item["state"] != "launched":
                item["state"] = "not_launched"
        base.save_json(pair / "pair.json", record)
        print("PAIR_FAILED:", pair, "Existing launched jobs preserved; no jobs killed.", file=sys.stderr, flush=True)
        raise
    print("PAIR:", pair, flush=True)
    for variant in VARIANTS:
        item = record["variants"][variant]
        print("{} RUN={} PID={} GPU={} UUID={}".format(variant.upper(), item["run"], item["pid"],
                                                       item["gpu_index"], item["gpu_uuid"]), flush=True)
    print("Launch acknowledged only; no GPU completion, causal diagnosis, or learning claim.", flush=True)
    return pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", required=True, type=Path)
    parser.add_argument("--payload", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("original-probe", "fixed-smoke"))
    parser.add_argument("--probe", type=Path, help="Completed original probe pair; required only for fixed-smoke")
    args = parser.parse_args()
    if (args.mode == "fixed-smoke") != (args.probe is not None):
        parser.error("--probe is required for fixed-smoke and forbidden for original-probe")
    launch(args.prepare.resolve(), args.payload.resolve(), args.mode, args.probe.resolve() if args.probe else None)


if __name__ == "__main__":
    main()
