"""Validate every original public function, method and dataclass constructor in isolated interpreters."""

import importlib
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path


def signature(item):
    return [(p.name, p.kind.name, None if p.default is p.empty else repr(p.default))
            for p in inspect.signature(item).parameters.values()]


def describe(root, defined):
    sys.path.insert(0, str(root))
    result = {}
    for package in ("ura", "scripts"):
        for path in sorted((root / package).rglob("*.py")):
            name = ".".join(path.relative_to(root).with_suffix("").parts).removesuffix(".__init__")
            mod = importlib.import_module(name)
            assert Path(mod.__file__).resolve() == path.resolve(), name
            result.update(public_members(name, mod, defined))
    return result


def public_members(prefix, obj, defined):
    for key, item in inspect.getmembers(obj):
        if key.startswith("_"):
            continue
        if defined and inspect.ismodule(obj):
            if key not in getattr(obj, "__all__", ()) and getattr(item, "__module__", None) != prefix:
                continue
        if defined and inspect.isclass(obj) and key not in vars(obj):
            continue
        name = f"{prefix}.{key}"
        if inspect.isfunction(item) or inspect.ismethod(item):
            yield name, signature(item)
        elif inspect.isclass(item) and item.__module__.split(".")[0] in ("ura", "scripts"):
            yield name, signature(item)
            yield from public_members(name, item, defined)
        elif isinstance(item, property):
            yield name, "property"


def extract(root, mode):
    cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--describe", str(root), mode]
    output = subprocess.check_output(cmd, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    return json.loads(output.splitlines()[-1])


def main(archive):
    original = extract(archive, "defined")
    candidate = extract(Path(__file__).resolve().parents[1], "available")
    missing = []
    changed = {}
    for name, args in original.items():
        supplied = candidate.get(name)
        if supplied is None:
            missing.append(name)
            continue
        extra = supplied[len(args):]
        if supplied[:len(args)] != args or any(default is None for _, _, default in extra):
            changed[name] = [args, supplied]
    print(json.dumps(dict(checked=len(original), changed=changed, missing=missing), indent=2))
    assert not changed and not missing


if __name__ == "__main__":
    if sys.argv[1] == "--describe":
        print(json.dumps(describe(Path(sys.argv[2]).resolve(), sys.argv[3] == "defined")))
    else:
        main(Path(sys.argv[1]).resolve())
