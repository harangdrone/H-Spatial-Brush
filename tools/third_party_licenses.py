#!/usr/bin/env python3
"""Collect the license texts of every crate linked into brush-cli for one target into one file.

    python tools/third_party_licenses.py --target <triple> --out <dir>/THIRD-PARTY-LICENSES.txt

The crates are those `cargo tree -p brush-cli -e normal --target <triple>` lists (build and dev dependencies are
not linked). For each crate the LICENSE / COPYING / NOTICE / COPYRIGHT / AUTHORS files of its published source are
copied as they are; for a git dependency the files at the top of its repository are taken as well. A crate that
ships no such file gets the standard text of its declared license from tools/license-texts/, with the authors and
repository of its Cargo.toml. The script stops when a crate has a license outside ALLOW, or when neither a file
nor a standard text is found. Crates under the MPL-2.0 are listed again with the address of their source.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXTS = ROOT / "tools" / "license-texts"
ALLOW = {"MIT", "MIT-0", "Apache-2.0", "Apache-2.0 WITH LLVM-exception", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Zlib", "0BSD",
         "Unlicense", "CC0-1.0", "BSL-1.0", "Unicode-3.0", "CDLA-Permissive-2.0", "MPL-2.0"}
FILES = re.compile(r"^(licen[sc]e|copying|notice|copyright|unlicense|authors|patents)([-_. ].*)?$|.*[-_.]licen[sc]e(\.\w+)?$", re.I)

ap = argparse.ArgumentParser()
ap.add_argument("--target", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()


def cargo(*args):
    return subprocess.run(["cargo", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def terms(expr):
    """The license names of an expression, and the alternatives (each a list joined by AND)."""
    e = (expr or "").replace("/", " OR ").replace("(", " ").replace(")", " ")
    alts = [[p.strip() for p in re.split(r"\s+AND\s+", alt) if p.strip()] for alt in re.split(r"\s+OR\s+", e)]
    return [x for x in alts if x]


meta = json.loads(cargo("metadata", "--format-version", "1", "--locked", "--filter-platform", a.target))
pkgs = {(p["name"], p["version"]): p for p in meta["packages"]}
tree = cargo("tree", "-p", "brush-cli", "-e", "normal", "--target", a.target, "--prefix", "none", "--locked", "--format", "{p}")
linked = sorted({tuple(re.match(r"(\S+) v(\S+)", line).groups()) for line in tree.splitlines() if line.strip()})

texts, order, sections, mpl, problems, standard = {}, [], [], [], [], 0


def ref(label, body):
    body = body.replace("\r\n", "\n").strip("\n")
    h = hashlib.sha256(body.encode()).hexdigest()
    if h not in texts:
        texts[h] = (len(texts) + 1, body)
        order.append(h)
    return f"    {label}: text {texts[h][0]}"


for name, version in linked:
    p = pkgs[(name, version)]
    if not p["source"]:                                    # the crates of this repository: its own LICENSE
        continue
    crate = Path(p["manifest_path"]).parent
    alts = terms(p["license"])
    if not alts and p.get("license_file"):
        alts = [["see file"]]
    usable = [alt for alt in alts if all(t in ALLOW or t == "see file" for t in alt)]
    if not usable:
        problems.append(f"{name} {version}: license '{p['license']}' is not in the allowed list")
        continue
    dirs = [crate]
    if p["source"].startswith("git+"):                     # a crate inside a repository: the files at the top apply to it
        q = crate
        while q.parent.parent.name != "checkouts" and len(q.parts) > 3:
            q = q.parent
            dirs.append(q)
    found = []
    for d in dirs:
        found += sorted(f for f in d.iterdir() if f.is_file() and FILES.match(f.name))
        for sub in ("LICENSES", "licenses", "license"):
            if (d / sub).is_dir():
                found += sorted(f for f in (d / sub).iterdir() if f.is_file())
    lines = [f"{name} {version}", f"    License: {p['license'] or 'see the files below'}"]
    if p.get("repository"):
        lines.append(f"    Source: {p['repository']}")
    if p.get("authors"):
        lines.append(f"    Authors: {', '.join(p['authors'])}")
    if found:
        lines += [ref(f.name, f.read_text(encoding="utf-8", errors="replace")) for f in found]
    else:                                                  # nothing in the published crate: the standard text of the license
        alt = next((x for x in usable if all((TEXTS / f"{t}.txt").exists() for t in x)), None)
        if not alt:
            problems.append(f"{name} {version}: no license file in the crate and no standard text for '{p['license']}'")
            continue
        lines.append("    The published crate contains no license file; the standard text applies:")
        lines += [ref(t, (TEXTS / f"{t}.txt").read_text(encoding="utf-8")) for t in alt]
        standard += 1
    if any("MPL-2.0" in alt for alt in alts) and not any("MPL-2.0" not in alt for alt in usable):
        mpl.append(f"    {name} {version}: {p.get('repository') or ''}  (https://crates.io/crates/{name}/{version})")
    sections.append("\n".join(lines))

if problems:
    sys.exit("third-party licenses incomplete:\n  " + "\n  ".join(problems))

out = ["Third-party software in brush-cli", "=" * 33, "",
       f"Target: {a.target}. brush-cli links the {len(sections)} crates listed below; their license texts follow the list.",
       "Brush itself is under the Apache License 2.0 (see LICENSE).", ""]
if mpl:
    out += ["Crates under the Mozilla Public License 2.0, used unmodified. Their source code is available at:", *mpl, ""]
out += ["Crates", "-" * 6, "", "\n\n".join(sections), "", "", "License texts", "-" * 13]
for h in order:
    n, body = texts[h]
    out += ["", f"----- text {n} " + "-" * 60, "", body]
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text("\n".join(out) + "\n", encoding="utf-8")
print(f"{a.out}: {len(sections)} crates, {len(texts)} different texts, {standard} with the standard text, {len(mpl)} under MPL-2.0")
