#!/usr/bin/env python3
"""End-to-end Inflect-Nano parity test for CI.

This script clones the original reference repository, dumps Python golden
tensors from the PyTorch checkpoints, converts those checkpoints to GGUF,
builds the C++ binary, dumps C++ tensors, and compares the two runs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path



REPO_URL = "https://huggingface.co/owensong/Inflect-Nano-v1/"
TEXT = "Hello, this is a test."


@dataclass
class Metric:
    name: str
    dtype: str
    count: int
    candidate_count: int
    ok: bool
    finite: bool = True
    cosine: float | None = None
    max_abs: float | None = None
    mean_abs: float | None = None
    mismatches: int | None = None
    note: str = ""


def run(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(cmd), flush=True)
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    return subprocess.run(cmd, cwd=cwd, env=merged_env, text=True, check=True)


def normalized_os() -> str:
    name = platform.system().lower()
    return {"darwin": "macos"}.get(name, name)


def normalized_arch() -> str:
    name = platform.machine().lower()
    return {
        "amd64": "x86_64",
        "x86_64": "x86_64",
        "aarch64": "arm64",
        "arm64": "arm64",
    }.get(name, name)


def default_binary_path(tts_dir: Path) -> Path:
    return tts_dir / "build" / f"{normalized_os()}-{normalized_arch()}" / "nanovoice"


def clone_reference(repo_url: str, ref_dir: Path, refresh: bool) -> None:
    if refresh and ref_dir.exists():
        shutil.rmtree(ref_dir)
    if not ref_dir.exists():
        ref_dir.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", repo_url, str(ref_dir)], cwd=ref_dir.parent)
    else:
        run(["git", "fetch", "--all", "--tags"], cwd=ref_dir)

    if shutil.which("git-lfs"):
        run(["git", "lfs", "pull"], cwd=ref_dir)


def ensure_weight(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"missing checkpoint: {path}")
    if path.stat().st_size < 1024:
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "git-lfs" in text:
            raise RuntimeError(
                f"{path} is still a Git LFS pointer. Install git-lfs and rerun, or run `git lfs pull` in the clone."
            )


def prepare_dictionary(tts_dir: Path, ref_dir: Path, cmudict_out: Path) -> None:
    cmudict_src = ref_dir / "third_party" / "tiny_tts_frontend" / "tiny_tts" / "text" / "cmudict.rep"
    if cmudict_src.exists():
        cmudict_out.parent.mkdir(parents=True, exist_ok=True)
        run([sys.executable, "compile_cmudict.py", str(cmudict_src), str(cmudict_out)], cwd=tts_dir)
        return

    raise FileNotFoundError(f"missing cmudict source: {cmudict_src}")


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(np.dot(a.reshape(-1), b.reshape(-1)) / denom)


def valid_f32(a: np.ndarray) -> bool:
    if not bool(np.all(np.isfinite(a))):
        return False
    if a.size == 0:
        return False
    return True


def compare_f32(name: str, golden: Path, candidate: Path, min_cosine: float, max_mean_abs: float) -> Metric:
    if not golden.exists() or not candidate.exists():
        return Metric(name, "f32", 0, 0, False, note="missing")
    a = np.fromfile(golden, dtype="<f4")
    b = np.fromfile(candidate, dtype="<f4")
    if a.shape != b.shape:
        return Metric(name, "f32", int(a.size), int(b.size), False, note="shape mismatch")
    finite = valid_f32(a) and valid_f32(b)
    diff = np.abs(a - b)
    cos = cosine(a, b)
    mean_abs = float(diff.mean() if diff.size else math.inf)
    max_abs = float(diff.max(initial=0.0))
    ok = finite and cos >= min_cosine and mean_abs <= max_mean_abs
    return Metric(name, "f32", int(a.size), int(b.size), ok, finite, cos, max_abs, mean_abs)


def compare_i32(name: str, golden: Path, candidate: Path) -> Metric:
    if not golden.exists() or not candidate.exists():
        return Metric(name, "i32", 0, 0, False, note="missing")
    a = np.fromfile(golden, dtype="<i4")
    b = np.fromfile(candidate, dtype="<i4")
    if a.shape != b.shape:
        return Metric(name, "i32", int(a.size), int(b.size), False, note="shape mismatch")
    mismatches = int(np.count_nonzero(a != b))
    return Metric(name, "i32", int(a.size), int(b.size), mismatches == 0, mismatches=mismatches)


def print_metric(metric: Metric) -> None:
    status = "ok" if metric.ok else "FAIL"
    if metric.dtype == "i32":
        print(f"{status:4} {metric.name}: count={metric.count} mismatches={metric.mismatches} {metric.note}")
    else:
        print(
            f"{status:4} {metric.name}: count={metric.count}/{metric.candidate_count} "
            f"cosine={metric.cosine} mean_abs={metric.mean_abs} max_abs={metric.max_abs} "
            f"finite={metric.finite} {metric.note}"
        )


def legacy_main(argv: list[str] | None = None) -> int:
    global np
    import numpy as np
    parser = argparse.ArgumentParser(description="Clone, convert, dump, and compare Inflect-Nano parity tensors.")
    parser.add_argument("--repo-url", default=REPO_URL)
    parser.add_argument("--work-dir", type=Path, default=Path("build/parity"))
    parser.add_argument("--text", default=TEXT)
    parser.add_argument("--speaker", default="mark")
    parser.add_argument("--binary", type=Path, default=None, help="Use this nanovoice executable instead of the default build/<os>-<arch>/nanovoice.")
    parser.add_argument("--skip-build", action="store_true", help="Do not run tools/build.sh; requires an existing --binary or default build/<os>-<arch>/nanovoice.")
    parser.add_argument("--refresh", action="store_true", help="Delete and reclone the reference repo.")
    parser.add_argument("--keep-going", action="store_true", help="Print all diagnostics before returning failure.")
    parser.add_argument("--min-acoustic-cosine", type=float, default=0.99999)
    parser.add_argument("--max-acoustic-mean-abs", type=float, default=1e-3)
    parser.add_argument("--min-audio-cosine", type=float, default=0.80)
    parser.add_argument("--max-audio-mean-abs", type=float, default=0.05)
    args = parser.parse_args(argv)

    tts_dir = Path(__file__).resolve().parents[1]
    work_dir = (tts_dir / args.work_dir).resolve() if not args.work_dir.is_absolute() else args.work_dir.resolve()
    ref_dir = work_dir / "Inflect-Nano-v1"
    py_dir = work_dir / "golden_python"
    cpp_dir = work_dir / "golden_cpp"
    converted_dir = work_dir / "converted"
    cmudict_path = work_dir / "cmudict.bin"
    wav_path = work_dir / "output.wav"

    clone_reference(args.repo_url, ref_dir, args.refresh)

    acoustic_pt = ref_dir / "weights" / "inflect_nano_v1_acoustic.pt"
    vocoder_pt = ref_dir / "weights" / "inflect_nano_v1_vocoder.pt"
    ensure_weight(acoustic_pt)
    ensure_weight(vocoder_pt)
    prepare_dictionary(tts_dir, ref_dir, cmudict_path)

    shutil.rmtree(py_dir, ignore_errors=True)
    shutil.rmtree(cpp_dir, ignore_errors=True)
    shutil.rmtree(converted_dir, ignore_errors=True)
    py_dir.mkdir(parents=True, exist_ok=True)
    cpp_dir.mkdir(parents=True, exist_ok=True)
    converted_dir.mkdir(parents=True, exist_ok=True)

    run(
        [
            sys.executable,
            "tools/dump-golden.py",
            "--text",
            args.text,
            "--speaker",
            args.speaker,
            "--out",
            str(py_dir),
            "--reference-root",
            str(ref_dir),
            "--acoustic",
            str(acoustic_pt),
            "--vocoder",
            str(vocoder_pt),
        ],
        cwd=tts_dir,
    )
    run(
        [
            sys.executable,
            "tools/convert.py",
            "--acoustic",
            str(acoustic_pt),
            "--vocoder",
            str(vocoder_pt),
            "--out_dir",
            str(converted_dir),
        ],
        cwd=tts_dir,
    )
    if args.binary is not None:
        binary = args.binary.resolve()
    else:
        binary = default_binary_path(tts_dir)

    if not args.skip_build:
        run(["./tools/build.sh"], cwd=tts_dir)
    if not binary.exists():
        raise FileNotFoundError(f"missing nanovoice executable: {binary}")

    run(
        [
            str(binary),
            "-a",
            str(converted_dir / "inflect_acoustic.gguf"),
            "-v",
            str(converted_dir / "inflect_vocoder.gguf"),
            "-d",
            str(cmudict_path),
            "-t",
            args.text,
            "-o",
            str(wav_path),
        ],
        cwd=tts_dir,
        env={"INFLECT_DUMP_DIR": str(cpp_dir)},
    )

    metrics: list[Metric] = []
    for name in ("phone_ids", "tone_ids", "lang_ids", "durations"):
        metrics.append(compare_i32(name, py_dir / f"{name}.i32", cpp_dir / f"{name}.i32"))

    acoustic_names = (
        "embed_sum",
        "enc_block_0",
        "enc_block_1",
        "enc_block_2",
        "enc_block_3",
        "enc_block_4",
        "encoded",
        "log_durations",
        "energy",
        "bright",
        "pitch",
        "regulated",
        "mel",
    )
    for name in acoustic_names:
        metrics.append(
            compare_f32(
                name,
                py_dir / f"{name}.f32",
                cpp_dir / f"{name}.f32",
                args.min_acoustic_cosine,
                args.max_acoustic_mean_abs,
            )
        )

    vocoder_names = ["vocoder_conv_pre"]
    for i in range(4):
        vocoder_names.append(f"vocoder_upsample_{i}")
        for j in range(3):
            vocoder_names.append(f"vocoder_resblock_{i}_{j}")
        vocoder_names.append(f"vocoder_resblock_avg_{i}")
    vocoder_names.extend(["vocoder_conv_post", "vocoder_tanh"])

    for name in vocoder_names:
        metrics.append(
            compare_f32(
                name,
                py_dir / f"{name}.f32",
                cpp_dir / f"{name}.f32",
                args.min_audio_cosine,
                args.max_audio_mean_abs,
            )
        )

    for name in ("audio_raw", "audio_normalized"):
        metrics.append(
            compare_f32(
                name,
                py_dir / f"{name}.f32",
                cpp_dir / f"{name}.f32",
                args.min_audio_cosine,
                args.max_audio_mean_abs,
            )
        )

    print("\nParity diagnostics")
    for metric in metrics:
        print_metric(metric)

    report_path = work_dir / "parity_report.json"
    report_path.write_text(json.dumps([asdict(m) for m in metrics], indent=2), encoding="utf-8")
    print(f"\nWrote {report_path}")
    print(f"Wrote {wav_path}")

    failed = [m for m in metrics if not m.ok]
    if failed:
        print("\nFailed metrics:", ", ".join(m.name for m in failed), file=sys.stderr)
        if args.keep_going:
            return 1
        return 1
    return 0


def test_tts_parity() -> None:
    """Pytest entry point."""
    rc = main([])
    assert rc == 0




def atom_main(argv: list[str]) -> int:
    """Run qualified Atom gates using saved host artifacts; no Python ML deps."""
    import runpy
    parser = argparse.ArgumentParser(description="Atom weight, feature and exact DSP gates.")
    parser.add_argument("--model-family", choices=("atom",), required=True)
    parser.add_argument("--golden", type=Path)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("build/atom-parity"))
    parser.add_argument("--network-only", action="store_true")
    parser.add_argument("--atom-quantize-probe", action="store_true", help="50-sentence, six-voice duration and aligned feature accuracy probe")
    parser.add_argument("--atom-candidate", type=Path, action="append", default=[], metavar="GGUF",
                        help="with --atom-quantize-probe, compare these GGUFs (exact activations) instead of precision modes")
    parser.add_argument("--atom-lexicon", type=Path)
    parser.add_argument("--text-file", type=Path, default=Path(__file__).with_name("atom-corpus.txt"))
    parser.add_argument("--atom-sweep", action="store_true", help="measure K/pruning/FIR grid against identical-noise exact DSP")
    parser.add_argument("--fold-modes", nargs="+", choices=("both", "none", "harmonic", "noise"), default=["both", "none"])
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    comparator = runpy.run_path(str(root / "tools/compare-dumps.py"))
    if args.atom_quantize_probe:
        if not args.atom_lexicon:
            parser.error("--atom-quantize-probe requires --atom-lexicon")
        return atom_quantize_probe(args, root, comparator)
    if args.golden is None:
        parser.error("--golden is required for parity and DSP sweeps")
    compare = comparator["atom_compare_case"]
    corpus = json.loads((args.golden / "corpus.json").read_text())
    cases = corpus["cases"]
    if not cases or len(set(cases)) != len(cases):
        parser.error("empty/duplicate corpus cases")
    if args.atom_sweep:
        return atom_sweep(args, root, comparator, cases)
    results, weights_checked = [], False
    binary, model = str(args.binary.resolve()), str(args.gguf.resolve())
    for name in cases:
        source = args.golden / name
        metadata = json.loads((source / "manifest.json").read_text())
        native = args.work_dir / name / "network"
        native.mkdir(parents=True, exist_ok=True)
        cmd = [binary, "--atom-model", model, "--voice", metadata["voice"],
               "--token-file", str((source / "tokens.txt").resolve()), "--atom-predict-only"]
        if not weights_checked:
            cmd.append("--atom-dump-weights")
        run(cmd, root, {"INFLECT_DUMP_DIR": str(native.resolve())})
        metrics = compare(source, native, "network")
        if not weights_checked:
            weights = comparator["atom_compare_weights"](args.gguf.with_suffix(".manifest.json"), native)
            results.append(dict(case="weights", metrics=weights, ok=all(v["ok"] for v in weights)))
            weights_checked = True
        if not args.network_only:
            exact = args.work_dir / name / "exact"
            exact.mkdir(parents=True, exist_ok=True)
            run([binary, "--atom-model", model, "--voice", metadata["voice"],
                 "--atom-features-dir", str(source.resolve()),
                 "--noise-file", str((source / "noise.f32").resolve()), "--atom-dsp", "exact",
                 "-o", str((exact / "audio.wav").resolve())], root,
                {"INFLECT_DUMP_DIR": str(exact.resolve())})
            metrics.extend(compare(source, exact, "dsp"))
        ok = all(v["ok"] for v in metrics)
        results.append(dict(case=name, metrics=metrics, ok=ok))
        print(("ok " if ok else "FAIL ") + name, flush=True)
        for metric in metrics:
            if not metric["ok"]:
                print("  " + json.dumps(metric), flush=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    report = args.work_dir / "report.json"
    report.write_text(json.dumps(dict(schema="atom-parity-v1", cases=results), indent=2, allow_nan=False) + "\n")
    failed = sum(not result["ok"] for result in results)
    print(f"Atom parity: {len(cases)} cases; {failed} failed groups; report={report}")
    return int(failed != 0)


def atom_quantize_probe(args, root, comparator) -> int:
    """Qualify timing separately; force F32 durations only for feature metrics."""
    import hashlib
    import tempfile
    sentences = [line.strip() for line in args.text_file.read_text().splitlines() if line.strip()]
    if len(sentences) < 50 or len(set(sentences)) != len(sentences):
        raise ValueError("quantization gate requires at least 50 distinct sentences")
    binary, model = str(args.binary.resolve()), str(args.gguf.resolve())
    modes = [(mode, model, ["--atom-precision", mode.split("-table")[0], "--atom-activations", "table"])
             for mode in ("f32-table", "int8", "int8-weights", "f16")]
    if args.atom_candidate:
        modes = [(path.stem, str(path.resolve()), []) for path in args.atom_candidate]
    voices = ["hope", "sophia", "cassidy", "james", "jasper", "mark"]
    read = comparator["atom_read_values"]
    args.work_dir.mkdir(parents=True, exist_ok=True)
    records = []

    def execute(command, directory=None):
        env = os.environ.copy()
        if directory:
            env["INFLECT_DUMP_DIR"] = str(directory)
        else:
            env.pop("INFLECT_DUMP_DIR", None)
        result = subprocess.run(command, cwd=root, env=env, text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
        return result.stdout

    with tempfile.TemporaryDirectory(prefix="atom-quant-", dir=args.work_dir.resolve()) as temp:
        temp = Path(temp)
        base, candidate = temp / "base", temp / "candidate"
        base.mkdir(); candidate.mkdir()
        token_file = temp / "tokens.txt"
        std = None
        for number, sentence in enumerate(sentences):
            native = execute([binary, "--model-family", "atom", "--atom-lexicon",
                              str(args.atom_lexicon.resolve()), "-t", sentence, "--atom-frontend-only"])
            token_file.write_text(native)
            for speaker, voice in enumerate(voices):
                command = [binary, "--atom-model", model, "--voice", voice,
                           "--token-file", str(token_file), "--atom-predict-only"]
                execute(command + (["--atom-dump-weights"] if std is None else []), base)
                if std is None:
                    std = read(base / "weights/f0_std.f32", "f32", 6)
                durations = read(base / "durations.i32", "i32")
                # Near-ties don't count: tokens whose reference duration
                # expm1(x) lies closer to a rounding boundary than F16
                # rounding of x moves it (|x| * 2^-11 relative).
                ties = [abs(math.expm1(x) % 1 - 0.5) < math.exp(x) * abs(x) * 2**-11
                        for x in read(base / "log_duration.f32", "f32", len(durations))]
                reference = {name: read(base / (name + ".f32"), "f32") for name in
                             ("f0_norm", "harmonic_log", "noise_log")}
                for mode, path, options in modes:
                    execute([binary, "--atom-model", path] + command[3:] + options +
                            ["--atom-alignment-durations", str(base / "durations.i32")], candidate)
                    actual = read(candidate / "durations.i32", "i32", len(durations))
                    record = dict(sentence=number, voice=voice, mode=mode, tokens=len(durations),
                                  duration_mismatches=sum(a != b and not tie for a, b, tie in zip(durations, actual, ties)),
                                  near_tie_mismatches=sum(a != b and tie for a, b, tie in zip(durations, actual, ties)),
                                  reference_frames=sum(durations), predicted_frames=sum(actual), features={})
                    for name, scale in (("f0_norm", std[speaker] * 1200 / math.log(2)),
                                        ("harmonic_log", 20 / math.log(10)),
                                        ("noise_log", 20 / math.log(10))):
                        values = read(candidate / (name + ".f32"), "f32", len(reference[name]))
                        differences = [(a-b)*scale for a,b in zip(values, reference[name])]
                        if not all(math.isfinite(v) for v in differences):
                            raise ValueError("nonfinite quantization feature")
                        record["features"][name] = dict(count=len(values),
                            squared_error=math.fsum(v*v for v in differences),
                            max_absolute=max(map(abs, differences)))
                    records.append(record)
            print(f"Atom precision probe: {number+1}/{len(sentences)} sentences, all six voices", flush=True)
    summary = []
    for mode, _, _ in modes:
        subset = [r for r in records if r["mode"] == mode]
        result = dict(mode=mode, cases=len(subset), tokens=sum(r["tokens"] for r in subset),
                      duration_mismatches=sum(r["duration_mismatches"] for r in subset),
                      near_tie_mismatches=sum(r["near_tie_mismatches"] for r in subset),
                      cases_with_duration_mismatch=sum(r["duration_mismatches"] > 0 for r in subset))
        result["duration_gate_passed"] = result["duration_mismatches"] == 0
        for name in ("f0_norm", "harmonic_log", "noise_log"):
            features = [r["features"][name] for r in subset]
            result[name] = dict(rms=math.sqrt(math.fsum(f["squared_error"] for f in features)/sum(f["count"] for f in features)),
                                max_absolute=max(f["max_absolute"] for f in features),
                                units="cents" if name == "f0_norm" else "dB")
        summary.append(result)
        print(json.dumps(result), flush=True)
    report = dict(schema="atom-precision-probe-v1", sentences=sentences, voices=voices,
        model_sha256=hashlib.sha256(args.gguf.read_bytes()).hexdigest(),
        feature_alignment="F32 reference durations; predicted durations are compared independently",
        activations="exact" if args.atom_candidate else "table in all candidates; exact F32 baseline", listening="pending",
        device_qualified=False, summary=summary, cases=records)
    (args.work_dir / "precision.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    # This is an experiment report. Failed experimental modes do not mask one another.
    return 0


def atom_sweep(args, root, comparator, cases) -> int:
    import csv
    import tempfile
    import time
    read = comparator["atom_read_values"]
    args.work_dir.mkdir(parents=True, exist_ok=True)
    totals = {}
    records = []
    # Keep only one candidate's arrays at a time; a sweep must not multiply
    # model/audio artifact storage by the number of parameter combinations.
    with tempfile.TemporaryDirectory(prefix="atom-sweep-", dir=args.work_dir) as temporary:
        temp = Path(temporary)
        for name in cases:
            source = args.golden / name
            metadata = json.loads((source / "manifest.json").read_text())
            base = [binary, "--atom-model", model, "--voice", metadata["voice"],
                    "--atom-features-dir", str(source.resolve()),
                    "--noise-file", str((source / "noise.f32").resolve()),
                    "-o", str((temp / "audio.wav").resolve())]
            environment = os.environ.copy()
            environment["INFLECT_DUMP_DIR"] = str(temp.resolve())
            subprocess.run(base + ["--atom-dsp", "exact"], cwd=root, env=environment,
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            reference = {branch: read(temp / (branch + ".f32"), "f32")
                         for branch in ("harmonic", "noise_wave", "audio")}
            powers = {branch: math.fsum(v*v for v in values) for branch, values in reference.items()}
            for fold in args.fold_modes:
                for step in (15, 30, 60):
                    for prune in (40, 50, 60):
                        cmd = base + ["--atom-dsp", "fast", "--atom-control-step", str(step),
                                      "--atom-prune-db", str(prune), "--atom-fold-fir", fold]
                        started = time.monotonic()
                        subprocess.run(cmd, cwd=root, env=environment, check=True,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        elapsed = time.monotonic() - started
                        stats = read(temp / "fast_stats.f64", "f64", 4)
                        key = (fold, step, prune)
                        row = totals.setdefault(key, dict(fold=fold, K=step, prune_db=prune,
                            blocks=0, skipped_blocks=0, kept=0, skipped_samples=0, samples=0,
                            elapsed_s=0.0, power={}, error={}, min_snr={}))
                        row["blocks"] += stats[0]
                        row["skipped_blocks"] += stats[1]
                        row["kept"] += stats[2]
                        row["skipped_samples"] += stats[3]
                        row["samples"] += len(reference["audio"])
                        row["elapsed_s"] += elapsed
                        record = dict(case=name, fold=fold, K=step, prune_db=prune)
                        for branch, golden in reference.items():
                            candidate = read(temp / (branch + ".f32"), "f32", len(golden))
                            snr = comparator["atom_snr"](golden, candidate)
                            error = math.fsum((a-b)**2 for a, b in zip(golden, candidate))
                            row["power"][branch] = row["power"].get(branch, 0) + powers[branch]
                            row["error"][branch] = row["error"].get(branch, 0) + error
                            row["min_snr"][branch] = min(row["min_snr"].get(branch, math.inf), snr)
                            record[branch + "_snr_db"] = snr if math.isfinite(snr) else None
                        records.append(record)
            print(f"swept {name}", flush=True)
    summary = []
    for row in totals.values():
        result = {k: row[k] for k in ("fold", "K", "prune_db")}
        result["average_harmonics_kept"] = row["kept"] / row["blocks"]
        result["average_harmonics_active"] = row["kept"] / (row["blocks"] - row["skipped_blocks"])
        result["skipped_sample_fraction"] = row["skipped_samples"] / row["samples"]
        result["host_process_rtf"] = row["elapsed_s"] * 24000 / row["samples"]
        for branch in ("harmonic", "noise_wave", "audio"):
            error, power = row["error"][branch], row["power"][branch]
            result[branch + "_snr_db"] = 10*math.log10(power/error) if error else None
            result[branch + "_min_snr_db"] = row["min_snr"][branch]
        summary.append(result)
    (args.work_dir / "sweep.json").write_text(json.dumps(dict(schema="atom-sweep-v1",
        reference_revision=corpus_revision(args.golden), cases=cases,
        summary=summary, measurements=records), indent=2, allow_nan=False) + "\n")
    with (args.work_dir / "sweep.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print("fold K prune kept harmonic_dB noise_dB sum_dB")
    for row in summary:
        print(f"{row['fold']:4} {row['K']:2} {row['prune_db']:2} "
              f"{row['average_harmonics_kept']:.2f} {row['harmonic_snr_db']:.2f} "
              f"{row['noise_wave_snr_db']:.2f} {row['audio_snr_db']:.2f}")
    return 0


def corpus_revision(golden: Path) -> str:
    return json.loads((golden / "corpus.json").read_text())["reference_revision"]


def atom_frontend_record(phones: str, vocab: dict[str, int]) -> dict:
    """Preserve upstream failures without inventing or dropping phone IDs."""
    from atom_common import phoneme_ids
    record = dict(phonemes=phones, ids=None)
    try:
        record["ids"] = phoneme_ids(phones, vocab)
    except ValueError as error:
        record["error"] = str(error)
    return record


def atom_frontend_oracle(argv: list[str]) -> int:
    """Host-only token oracle, or dependency-free comparison in the workspace."""
    parser = argparse.ArgumentParser(description=atom_frontend_oracle.__doc__)
    parser.add_argument("--model-family", choices=("atom",), required=True)
    parser.add_argument("--atom-frontend-oracle", action="store_true", required=True)
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--text-file", type=Path, default=Path(__file__).with_name("atom-corpus.txt"))
    parser.add_argument("--work-dir", type=Path, default=Path("build/atom-frontend"))
    parser.add_argument("--oracle-file", type=Path, help="compare a saved host oracle instead of importing Misaki")
    parser.add_argument("--rule-only", action="store_true", help="skip the POS frontend and its spaCy model asset")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--atom-lexicon", type=Path)
    args = parser.parse_args(argv)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if args.oracle_file:
        if not args.binary or not args.atom_lexicon:
            parser.error("oracle comparison requires --binary and --atom-lexicon")
        oracle = json.loads(args.oracle_file.read_text())
        if oracle.get("schema") != "atom-frontend-oracle-v1":
            raise ValueError("unsupported frontend oracle")
        if (any("pos" in case for case in oracle["cases"]) and
                oracle.get("frontend_sources", {}).get("pos") != "native_mini_text_espeak"):
            raise ValueError("regenerate the frontend oracle: POS must include the upstream eSpeak fallback")
        from atom_common import REFERENCE_REVISION, VOCAB_SHA256, sha256_file
        if (oracle.get("reference_revision") != REFERENCE_REVISION or
                oracle.get("vocab_sha256") != VOCAB_SHA256):
            raise ValueError("frontend oracle revision or vocabulary differs")
        cases = []
        for source in oracle["cases"]:
            command = [str(args.binary.resolve()), "--model-family", "atom", "--atom-lexicon",
                       str(args.atom_lexicon.resolve()), "-t", source["text"], "--atom-frontend-only"]
            result = subprocess.run(command, text=True, capture_output=True)
            ids = [int(v) for v in result.stdout.split()] if result.returncode == 0 else None
            record = dict(text=source["text"], ids=ids, error=result.stderr if result.returncode else None)
            for variant in ("rule", "pos"):
                if variant in source:
                    expected = source[variant]["ids"]
                    record[variant + "_reference_rejected"] = expected is None
                    record[variant + "_exact"] = expected is not None and ids == expected
                    record[variant + "_phonemes"] = source[variant]["phonemes"]
            cases.append(record)
        summary = {}
        for variant in ("rule", "pos"):
            available = [c for c in cases if variant + "_exact" in c]
            selected = [c for c in available if not c[variant + "_reference_rejected"]]
            if available:
                matched = sum(c[variant + "_exact"] for c in selected)
                summary[variant] = dict(sentences=len(selected), exact=matched,
                    reference_rejected=len(available)-len(selected),
                    native_accepted_reference_rejections=sum(c["ids"] is not None for c in available
                        if c[variant + "_reference_rejected"]),
                    token_exact_sentence_match_rate=matched/len(selected) if selected else None,
                    mismatch_rate=(len(selected)-matched)/len(selected) if selected else None)
        # Blank-POS upstream drops commas/periods. Show their effect separately
        # so the POS comparison also exposes pronunciation differences.
        without_stops = lambda ids: [i for i in ids if i not in (3, 4)] if ids is not None else None
        selected = [(source, case) for source, case in zip(oracle["cases"], cases)
                    if "pos" in source and source["pos"]["ids"] is not None]
        if selected:
            matched = sum(without_stops(case["ids"]) == without_stops(source["pos"]["ids"])
                          for source, case in selected)
            summary["pos"]["ignoring_commas_and_periods"] = dict(exact=matched,
                token_exact_sentence_match_rate=matched/len(selected), mismatch_rate=(len(selected)-matched)/len(selected))
            both = [source for source, _ in selected if "rule" in source and source["rule"]["ids"] is not None]
            if both:
                matched = sum(source["rule"]["ids"] == source["pos"]["ids"] for source in both)
                matched_without_stops = sum(without_stops(source["rule"]["ids"]) ==
                    without_stops(source["pos"]["ids"]) for source in both)
                summary["upstream_rule_vs_pos"] = dict(sentences=len(both), exact=matched,
                    mismatch_rate=(len(both)-matched)/len(both),
                    mismatch_rate_ignoring_commas_and_periods=(len(both)-matched_without_stops)/len(both))
        report = dict(schema="atom-frontend-comparison-v1", reference_revision=REFERENCE_REVISION,
                      oracle_sha256=sha256_file(args.oracle_file),
                      frontend_sources=oracle.get("frontend_sources", {}),
                      host_compatibility=oracle.get("host_compatibility", []),
                      summary=summary, cases=cases)
        (args.work_dir / "frontend-report.json").write_text(json.dumps(report, indent=2)+"\n")
        print(json.dumps(summary, indent=2))
        eligible = [c for c in cases if c.get("rule_reference_rejected") is False]
        return 0 if eligible and all(c["rule_exact"] for c in eligible) else 1
    if not args.reference_root:
        parser.error("host oracle generation requires --reference-root")
    from atom_common import (REFERENCE_REVISION, VOCAB_SHA256, sha256_file,
                             ensure_hashlib_file_digest)
    ensure_hashlib_file_digest()
    root = args.reference_root.resolve()
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip() != REFERENCE_REVISION:
        raise ValueError("reference checkout revision differs")
    if sha256_file(root / "vocab.json") != VOCAB_SHA256:
        raise ValueError("reference vocabulary differs")
    sys.path.insert(0, str(root))
    from atom_rule_misaki_20261024 import make_rule_misaki
    frontends = {"rule": make_rule_misaki()}
    host_compatibility = []
    if not args.rule_only:
        # Match atom_preview_cli's default --frontend misaki, including its
        # required bundled eSpeak fallback for dictionary misses.
        import native_mini_text_espeak
        from atom_common import frontend_host_compatibility
        with frontend_host_compatibility(native_mini_text_espeak) as host_compatibility:
            frontends["pos"] = native_mini_text_espeak.make_offline_misaki()
    vocab = json.loads((root / "vocab.json").read_text())
    sentences = [s.strip() for s in args.text_file.read_text().splitlines() if s.strip()]
    if not sentences:
        raise ValueError("empty frontend corpus")
    cases = []
    for text in sentences:
        case = dict(text=text)
        for name, frontend in frontends.items():
            phones, _ = frontend(text)
            case[name] = atom_frontend_record(phones, vocab)
            if case[name]["ids"] is None:
                print(f"Recorded upstream rejection (continuing): frontend={name} "
                      f"text={text!r}: {case[name]['error']}", flush=True)
        cases.append(case)
    report = dict(schema="atom-frontend-oracle-v1", reference_revision=REFERENCE_REVISION,
                  vocab_sha256=VOCAB_SHA256,
                  frontend_sources={name: "native_mini_text_espeak" if name == "pos"
                                    else "atom_rule_misaki_20261024" for name in frontends},
                  host_compatibility=host_compatibility,
                  cases=cases)
    path = args.work_dir / "oracle.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    print(f"Wrote {path}: {len(cases)} sentences, frontends={','.join(frontends)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--model-family" in argv and "atom" in argv:
        if "--atom-frontend-oracle" in argv:
            return atom_frontend_oracle(argv)
        return atom_main(argv)
    return legacy_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
