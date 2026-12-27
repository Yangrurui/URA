"""Regenerate the zoo in a fresh directory. Never run the default in-place writers."""

import hashlib
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

from ura.zoo import harvest_commercial as commercial
from ura.zoo import procedural_morph as procedural
from ura.zoo import registry, verify_zoo


def rebuild(root):
    root.mkdir()
    commercial.COMMERCIAL_DIR = root / "commercial"
    commercial.COMMERCIAL_MANIFEST = commercial.COMMERCIAL_DIR / "commercial_manifest.json"
    procedural.COMMERCIAL_MANIFEST = commercial.COMMERCIAL_MANIFEST
    procedural.PROCEDURAL_DIR = root / "procedural"
    procedural.PROCEDURAL_MANIFEST = procedural.PROCEDURAL_DIR / "procedural_manifest.json"
    registry.COMMERCIAL_MANIFEST = commercial.COMMERCIAL_MANIFEST
    registry.PROCEDURAL_MANIFEST = procedural.PROCEDURAL_MANIFEST
    if commercial.harvest_all()["num_commercial"] != 23:
        raise ValueError("Incomplete commercial models")
    if procedural.generate_all()["num_procedural"] != 45:
        raise ValueError("Incomplete procedural models")


def registered_files(root):
    entries = registry._load_registry(force_reload=True)
    assert len(entries) == 68
    reused = {cfg["robot_id"]: cfg["src_xml"] for cfg in commercial.COMMERCIAL_SPECS if cfg.get("preserve_original")}
    files = {name: Path(entry.mjcf_path).resolve() for name, entry in entries.items()}
    assert {name: p for name, p in files.items() if not p.is_relative_to(root)} == {
        name: Path(path).resolve() for name, path in reused.items()
    }
    return files


def check(files):
    segment = verify_zoo._load_sample_g1_segment()
    for name in sorted(files):
        result = verify_zoo.verify_one_robot((name, *segment))
        print(name, result["all_ok"], flush=True)
        yield result


def digest(path, root):
    data = path.read_bytes()
    if path.suffix == ".json":
        data = data.replace(bytes(root), b"<output>")
        data = json.dumps(json.loads(data), sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def run(out):
    rebuild(out)
    files = registered_files(out)
    unused = sorted(str(f.relative_to(out)) for f in set(out.rglob("*.xml")) - set(files.values()))
    hashes = {name: digest(f, out) for name, f in files.items()}
    for manifest in (registry.COMMERCIAL_MANIFEST, registry.PROCEDURAL_MANIFEST):
        hashes[manifest.name] = digest(manifest, out)
    tests = list(check(files))
    report = dict(source=registry.__file__, hashes=hashes, unused=unused, checks=tests)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    assert all(test["all_ok"] for test in tests)


def compiled_hash(root, name):
    path, = root.glob(f"*/{name}/{name}.xml")
    model = mujoco.MjModel.from_xml_path(str(path))
    data = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, data)
    return hashlib.sha256(data).hexdigest()


def compare(left, right):
    a, b = (json.loads((root / "report.json").read_text()) for root in (left, right))
    assert not b["unused"] and a["hashes"].keys() == b["hashes"].keys()
    changed = [k for k, value in a["hashes"].items() if b["hashes"][k] != value]
    assert not any(name.endswith(".json") for name in changed)
    compiled = {name: [compiled_hash(root, name) for root in (left, right)] for name in changed}
    assert all(x == y for x, y in compiled.values())
    print(json.dumps(dict(compiled=compiled, old_unused=a["unused"], new_unused=b["unused"]), indent=2))


if __name__ == "__main__":
    paths = [Path(arg).resolve() for arg in sys.argv[1:]]
    if len(paths) == 1:
        run(*paths)
    else:
        compare(*paths)
