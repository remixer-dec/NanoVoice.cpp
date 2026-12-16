"""Format and provenance contracts for the qualified Atom v3 export."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from contextlib import contextmanager
import subprocess
from pathlib import Path

ARCHITECTURE = "inflect-atom-v3"
REFERENCE_URL = "https://huggingface.co/owensong/Inflect-Atom-v3"
REFERENCE_REVISION = "1f06119fd84c0156132382ff7519cdcea6d48e46"
MODEL_SOURCE = "atom_dsp_model_20261024.py"
MODEL_SHA256 = "6fcb066f4fba0cae684df784290611a2c3fe3a3949ca85e5db97df64134c5d72"
CHECKPOINT_SHA256 = "aad761146483f24f2669223e54bc66db6cfb869da9a4f2fdc969b7e03f9f8e96"
VOCAB_SHA256 = "8d65b0188b77eafc60751dac42bbac7ab5f5685074af44db91d1877b42dc1d7c"
VOICES = ("hope", "sophia", "cassidy", "james", "jasper", "mark")
FIXED_CONFIG = dict(vocab_size=178, width=64, speaker_count=6, speaker_width=8,
                    sample_rate=24000, hop_length=300, n_fft=1024, harmonics=80,
                    harmonic_bands=40, noise_bands=24)


@contextmanager
def frontend_host_compatibility(frontend_module):
    """Accept this interpreter's standard site installs without changing upstream files.

    The reference's prefix-only Torch check rejects legitimate user-site and
    distro installs. Other constructor/version/asset checks stay in effect.
    """
    import site
    import sys

    original = frontend_module._dependency_status
    applied = []

    def dependency_status():
        try:
            return original()
        except frontend_module.FrontendUnavailable as error:
            if str(error) != ("Torch from another environment refused; "
                              "use the complete chosen G2P environment"):
                raise
            torch = sys.modules.get("torch")
            origin = Path(torch.__file__).resolve() if getattr(torch, "__file__", None) else None
            roots = list(site.getsitepackages())
            if site.ENABLE_USER_SITE:
                user_sites = site.getusersitepackages()
                roots.extend([user_sites] if isinstance(user_sites, str) else user_sites)
            if origin is None or not any(
                    origin == (Path(root) / "torch" / "__init__.py").resolve() for root in roots):
                raise frontend_module.FrontendUnavailable(
                    f"Torch is outside this interpreter's standard package directories: "
                    f"torch={origin}, python={sys.executable}, prefix={sys.prefix}. "
                    "Run the command with the Python that owns this Torch installation.") from error
            info = dict(imported_by_dependency=True, direct_import_by_this_module=False,
                        path=str(origin), version=str(torch.__version__),
                        cuda_initialized=bool(torch.cuda.is_initialized()),
                        compatibility="current-interpreter-site-packages")
            if not applied:
                applied.append(dict(policy=info["compatibility"], torch_path=str(origin),
                                    python=sys.executable, prefix=sys.prefix))
                print(f"Using existing Torch from this interpreter's site packages: {origin}", flush=True)
            return info

    frontend_module._dependency_status = dependency_status
    try:
        yield applied
    finally:
        frontend_module._dependency_status = original


def ensure_hashlib_file_digest() -> None:
    """Allow the unchanged upstream hash helpers to run on Python 3.10."""
    if hasattr(hashlib, "file_digest"):
        return

    def file_digest(fileobj, digest, /, *, _bufsize=2**18):
        result = hashlib.new(digest) if isinstance(digest, str) else digest()
        while True:
            block = fileobj.read(_bufsize)
            if not block:
                break
            result.update(block)
        return result

    hashlib.file_digest = file_digest


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_shapes() -> dict[str, tuple[int, ...]]:
    shapes = {"regulator_sigma": (), "theta": (80,), "fir": (65,),
              "f0_mean": (6,), "f0_std": (6,), "phoneme.weight": (178, 64),
              "speaker.weight": (6, 8)}

    def affine(name, shape):
        shapes[name + ".weight"] = tuple(shape)
        shapes[name + ".bias"] = (shape[0],)

    def ffn(name):
        affine(name + ".net.0", (128, 64))
        affine(name + ".net.2", (64, 128))

    affine("speaker_projection", (64, 8))
    affine("encoder_conv.conv", (128, 64, 5))
    ffn("encoder_ffn")
    for i in range(4):
        affine(f"encoder_norms.{i}", (64,))
        affine(f"encoder_ffn_norms.{i}", (64,))
    for suffix in ("", "_reverse"):
        for name, shape in (("weight_ih", (96, 64)), ("weight_hh", (96, 32)),
                            ("bias_ih", (96,)), ("bias_hh", (96,))):
            shapes[f"encoder_gru.{name}_l0{suffix}"] = shape
    affine("gru_projection", (64, 64))
    for name in ("duration_predictor", "pitch_predictor"):
        affine(name + ".depthwise", (64, 1, 3))
        affine(name + ".project", (32, 64, 1))
        affine(name + ".output", (1, 32))
    for i in range(9):
        affine(f"decoder_layers.{i}.depthwise", (64, 1, 5))
        affine(f"decoder_layers.{i}.norm", (64,))
    for i in range(3):
        ffn(f"decoder_ffns.{i}")
    for name, count in (("frame_pitch", 1), ("frame_voiced", 1),
                        ("harmonic_head", 40), ("noise_head", 24)):
        affine(name, (count, 64))
    return shapes


def load_reference(root: Path):
    """Import only the pinned local architecture; load checkpoint as data."""
    import torch

    root = root.resolve()
    for filename, expected in ((MODEL_SOURCE, MODEL_SHA256),
                               ("export.pt", CHECKPOINT_SHA256),
                               ("vocab.json", VOCAB_SHA256)):
        path = root / filename
        if sha256_file(path) != expected:
            raise ValueError(f"{path}: SHA-256 does not match qualified Atom v3")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                       text=True).strip()
    if revision != REFERENCE_REVISION:
        raise ValueError(f"checkout must be pinned to {REFERENCE_REVISION}, got {revision}")
    spec = importlib.util.spec_from_file_location("_atom_v3_qualified", root / MODEL_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    payload = torch.load(root / "export.pt", map_location="cpu", weights_only=True)
    if payload.get("parameters") != 157190:
        raise ValueError("unsupported Atom parameter count")
    config, state = payload["config"], payload["state"]
    if any(config.get(k) != v for k, v in FIXED_CONFIG.items()):
        raise ValueError("unsupported Atom configuration")
    if set(state) != set(tensor_shapes()):
        raise ValueError("Atom tensor catalog mismatch")
    for name, shape in tensor_shapes().items():
        tensor = state[name]
        if tuple(tensor.shape) != shape or tensor.dtype != torch.float32:
            raise ValueError(f"unexpected shape/dtype for {name}")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"non-finite weights: {name}")
    model = module.AtomDSP(config).cpu().eval()
    model.load_state_dict(state, strict=True)
    vocab = json.loads((root / "vocab.json").read_text(encoding="utf-8"))
    return model, payload, vocab


def phoneme_ids(phonemes: str, vocab: dict[str, int]) -> list[int]:
    if not 1 <= len(phonemes) <= 510:
        raise ValueError("expected 1..510 phonemes")
    try:
        return [0, *(vocab[c] for c in phonemes), 0]
    except KeyError as error:
        raise ValueError(f"unknown Atom phoneme: {error.args[0]!r}") from error


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
