"""Net source size, gross deleted lines and exact repeated Python statements."""
import ast
import difflib
import json
import sys
from pathlib import Path

LIVE = Path(__file__).resolve().parents[1]


def files(root, folders):
    return {
        p.relative_to(root): p.read_text().splitlines()
        for d in folders for p in (root / d).rglob("*")
        if p.suffix in (".py", ".sh") and p.is_file()
    }


def duplicates(tree):
    locations = {}
    for path, lines in tree.items():
        if path.suffix != ".py":
            continue
        for node in ast.walk(ast.parse("\n".join(lines))):
            if not isinstance(node, ast.stmt) or isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if node.end_lineno - node.lineno < 4:
                continue
            locations.setdefault(ast.dump(node), []).append(f"{path}:{node.lineno}")
    return sorted(sorted(items) for items in locations.values() if len(items) > 1)


def compare(root, *folders):
    before, after = files(root, folders), files(LIVE, folders)
    rows = {}
    for p in sorted(before.keys() | after.keys()):
        a, b = before.get(p, []), after.get(p, [])
        matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
        common = sum(m.size for m in matcher.get_matching_blocks())
        rows[str(p)] = dict(before=len(a), after=len(b), removed=len(a)-common, added=len(b)-common)
    totals = {key: sum(r[key] for r in rows.values()) for key in ("before", "after", "removed", "added")}
    assert totals["before"] - totals["removed"] + totals["added"] == totals["after"]
    result = dict(totals=totals, files=rows)
    if "ura" in folders:
        result["repeated_statements"] = dict(before=duplicates(before), after=duplicates(after))
    return result


if __name__ == "__main__":
    original = Path(sys.argv[1])
    assert (original / "ura").is_dir()
    print(json.dumps(dict(
        production=compare(original, "ura", "scripts"),
        tests=compare(original, "tests", "tmp_audit"),
        verification=compare(original, "verification"),
    ), indent=2))
