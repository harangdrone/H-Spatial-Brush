#!/usr/bin/env python3
"""Collect the license texts of every crate linked into brush-cli for one target into one file.

    python tools/third_party_licenses.py --target <triple> --out <dir>/THIRD-PARTY-LICENSES.txt

The crates are those `cargo tree -p brush-cli --no-default-features -e normal --target <triple>` lists, the features of
the released packages (build and dev dependencies are
not linked). For each crate the LICENSE / COPYING / NOTICE / COPYRIGHT / AUTHORS files of its published source are
copied as they are; for a git dependency the files at the top of its repository are taken as well. A crate that
ships no such file is used under the Apache License 2.0 when its license allows that; otherwise the license files of
its repository, kept in tools/license-texts/crates/<name>-<version>/, are used. The script stops when a crate has a license outside ALLOW, or when neither a file
nor a standard text is found. Crates under the MPL-2.0 are listed again with the address their source of that version is downloaded from.
The notices of the Rust standard library (toolchain component rust-docs) are copied next to the file.
"""
import argparse
import hashlib
import html
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXTS = ROOT / "tools" / "license-texts"
ALLOW = {"MIT", "MIT-0", "Apache-2.0", "Apache-2.0 WITH LLVM-exception", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Zlib", "0BSD",
         "Unlicense", "CC0-1.0", "BSL-1.0", "Unicode-3.0", "CDLA-Permissive-2.0", "MPL-2.0"}
# Crates (name: version) whose repository was checked and has no license file either.
NO_UPSTREAM_FILE = {"genawaiter": "0.99.1", "genawaiter-macro": "0.99.1", "indicatif-log-bridge": "0.2.3", "pack1": "1.1.0",
                    "utf8-chars": "3.0.7", "buildid": "1.0.5"}
# Crates whose Cargo.toml names no repository.
REPOSITORY = {"zune-inflate": "https://github.com/etemesi254/zune-image"}
FILES = re.compile(r"^(licen[sc]es?|copying|notices?|copyright|unlicense|authors|contributors|patents|attribution|acknowledge?ments?|credits|"
                   r"third[-_. ]?party)([-_. ].*)?$|.*[-_.](licen[sc]e|notices?)(\.\w+)?$", re.I)
# Folders of a crate that are not part of what is compiled into the program.
SKIP_DIRS = {"tests", "test", "benches", "examples", "fuzz", "target", "scripts", "ci", ".github"}
# Files other than Rust source that carry a copyright or license text of their own in their first lines. XML files (the
# Wayland protocol descriptions) have it in a <copyright> element, which is copied into the output. For any other such
# file the crate must be listed here (name: version) after checking that its license files cover the header.
HEADER_SUFFIXES = {".xml", ".c", ".h", ".cc", ".cpp", ".hpp", ".m", ".mm", ".s", ".asm", ".inc", ".glsl", ".wgsl", ".txt", ".py", ".js"}
HEADER_RE = re.compile(r"copyright|permission is hereby granted|licensed under|redistribution and use", re.I)
HEADERS_CHECKED = {"icu_properties": "2.4.0"}          # data/prop_numbers.txt: Unicode, Inc., the license in the crate's LICENSE file

# A notice in the comment at the top of a Rust file: a copyright line or license text, or the origin of code taken from elsewhere.
RS_NOTICE = re.compile(r"copyright|permission is hereby granted|redistribution and use|\borigin:|ported from|derived from|"
                       r"adapted from|translated from|taken from|based on code", re.I)


# A notice inside a file, not at its top: crate -> (file, pattern, license text in tools/license-texts/, what it is). The doc comment
# around the pattern is listed, followed by that text.
IN_FILE = {"burn-optim": [("src/optim/lbfgs.rs", r"Ported from \[pytorch\]", "pytorch-LICENSE.txt",
                           "the license of PyTorch (https://github.com/pytorch/pytorch LICENSE at v2.16.0, commit 27e20e8715c941909a0fabc8d9efb408936a04b1)")]}


def doc_comment(path, pattern):
    """The run of comment lines around the first line that matches."""
    rows = path.read_text(encoding="utf-8", errors="replace").split("\n")
    i = next(k for k, ln in enumerate(rows) if re.search(pattern, ln))
    a = b = i
    while a > 0 and rows[a - 1].strip().startswith("//"):
        a -= 1
    while b + 1 < len(rows) and rows[b + 1].strip().startswith("//"):
        b += 1
    return "\n".join(rows[a:b + 1])


def rs_header(path):
    """The comment lines at the top of a Rust source file (line comments and block comments, up to the first line of code)."""
    out, block = [], False
    for ln in path.read_text(encoding="utf-8", errors="replace").split("\n")[:200]:
        t = ln.strip()
        if block:
            out.append(ln)
            block = "*/" not in t
        elif t.startswith("/*"):
            out.append(ln)
            block = "*/" not in t
        elif t.startswith("//") or not t:
            out.append(ln)
        else:
            break
    return "\n".join(out).strip("\n")


ap = argparse.ArgumentParser()
ap.add_argument("--target", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()


def cargo(*args):
    return subprocess.run(["cargo", *args], cwd=ROOT, check=True, capture_output=True, text=True, encoding="utf-8").stdout


def terms(expr):
    """The license names of an expression, and the alternatives (each a list joined by AND)."""
    e = (expr or "").replace("/", " OR ").replace("(", " ").replace(")", " ")
    alts = [[p.strip() for p in re.split(r"\s+AND\s+", alt) if p.strip()] for alt in re.split(r"\s+OR\s+", e)]
    return [x for x in alts if x]


meta = json.loads(cargo("metadata", "--format-version", "1", "--locked", "--filter-platform", a.target))
pkgs = {(p["name"], p["version"]): p for p in meta["packages"]}
tree = cargo("tree", "-p", "brush-cli", "--no-default-features", "-e", "normal", "--target", a.target, "--prefix", "none", "--locked", "--format", "{p}")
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
    crate = Path(p["manifest_path"]).parent
    copied = not p["source"] and (ROOT / "third_party") in crate.parents   # a changed copy of another project's crate
    if not p["source"] and not copied:                     # the crates of this repository: its own LICENSE
        continue
    alts = terms(p["license"])
    if not alts and p.get("license_file"):
        alts = [["see file"]]
    usable = [alt for alt in alts if all(t in ALLOW or t == "see file" for t in alt)]
    if not usable:
        problems.append(f"{name} {version}: license '{p['license']}' is not in the allowed list")
        continue
    dirs = [crate]
    if copied:                                             # the license files are at the top of the copied folder
        dirs.append(next(q for q in crate.parents if q.parent == ROOT / "third_party"))
    elif p["source"].startswith("git+"):                     # a crate inside a repository: the files at the top apply to it
        q = crate
        while q.parent.parent.name != "checkouts" and len(q.parts) > 3:
            q = q.parent
            dirs.append(q)
    found, inner, headers, unchecked = [], [], [], []
    for d in dirs:
        found += sorted(f for f in d.iterdir() if f.is_file() and FILES.match(f.name))
        for sub in ("LICENSES", "licenses", "license"):
            if (d / sub).is_dir():
                found += sorted(f for f in (d / sub).iterdir() if f.is_file())
    # a file that holds only the path of another file (a link stored as text): the file it names, at the top of the repository, is in the list
    found = [f for f in found if not re.fullmatch(r"\.\./[\w./-]+", f.read_text(encoding="utf-8", errors="replace").strip())]
    for f in sorted(crate.rglob("*")):                     # license files further inside the crate, and notices in file headers
        rel = f.relative_to(crate)
        if not f.is_file() or len(rel.parts) < 2 or SKIP_DIRS & set(rel.parts[:-1]) or f in found:
            if not (f.is_file() and len(rel.parts) == 1 and f.suffix.lower() in HEADER_SUFFIXES and f not in found):
                continue
        if len(rel.parts) > 1 and FILES.match(f.name) and f.suffix.lower() != ".rs":
            inner.append(f)
        elif f.suffix.lower() in HEADER_SUFFIXES:
            head = f.read_bytes()[:4000].decode("utf-8", errors="replace")
            if f.suffix.lower() == ".xml":
                m = re.search(r"<copyright>(.*?)</copyright>", f.read_text(encoding="utf-8", errors="replace"), re.S)
                if m:
                    headers.append((rel.as_posix(), "\n".join(line.strip() for line in html.unescape(m.group(1)).strip().splitlines())))
                elif HEADER_RE.search(head):
                    unchecked.append(rel.as_posix())
            elif HEADER_RE.search(head):
                unchecked.append(rel.as_posix())
        elif f.suffix.lower() == ".rs":                    # a Rust file whose first comment carries a notice of its own
            top = rs_header(f)
            if top and RS_NOTICE.search(top):
                headers.append((rel.as_posix(), top))
    for rel, pattern, text, what in IN_FILE.get(name, []):  # stops (StopIteration, missing file) when the file no longer has it
        headers.append((rel, doc_comment(crate / rel, pattern) + f"\n\n[{what}]\n\n" + (TEXTS / text).read_text(encoding="utf-8").rstrip("\n")))
    if unchecked and HEADERS_CHECKED.get(name) != version:
        problems.append(f"{name} {version}: files with a notice of their own ({', '.join(unchecked[:5])}); check them and list the crate in HEADERS_CHECKED")
        continue
    lines = [f"{name} {version}", f"    License: {p['license'] or 'see the files below'}"]
    if copied:
        lines.append(f"    A changed copy in {crate.relative_to(ROOT).as_posix()} of this repository; see CHANGES.md in {dirs[1].relative_to(ROOT).as_posix()}.")
    if not p.get("repository") and name in REPOSITORY:
        p["repository"] = REPOSITORY[name]
    if p.get("repository"):
        lines.append(f"    Source: {p['repository']}")
    if p.get("authors"):
        lines.append(f"    Authors: {', '.join(p['authors'])}")
    if found:
        lines += [ref(f.name, f.read_text(encoding="utf-8", errors="replace")) for f in found]
    else:                                                  # nothing in the published crate
        extra = TEXTS / "crates" / f"{name}-{version}"
        apache = [["Apache-2.0"]] if ["Apache-2.0"] in usable else []
        if extra.is_dir() and not apache:                  # the files of its repository, kept in tools/license-texts/crates/
            lines.append("    The published crate contains no license file; the files below are from its repository:")
            lines.append("    " + (extra / "SOURCE.txt").read_text(encoding="utf-8").strip().replace("\n", "\n    "))
            lines += [ref(f.name, f.read_text(encoding="utf-8", errors="replace")) for f in sorted(extra.iterdir()) if f.name != "SOURCE.txt"]
        elif apache:                                       # a choice that includes the Apache License 2.0, or that license alone
            lines.append("    The published crate contains no license file. Used under the Apache License 2.0:")
            lines.append(ref("Apache-2.0", (TEXTS / "Apache-2.0.txt").read_text(encoding="utf-8")))
            if extra.is_dir():                             # NOTICE and similar files of its repository
                lines.append("    " + (extra / "SOURCE.txt").read_text(encoding="utf-8").strip().replace("\n", "\n    "))
                lines += [ref(f.name, f.read_text(encoding="utf-8", errors="replace")) for f in sorted(extra.iterdir()) if f.name != "SOURCE.txt"]
        elif NO_UPSTREAM_FILE.get(name) == version and all((TEXTS / f"{t}.txt").exists() for t in usable[0]):
            lines.append("    Neither the published crate nor its repository contains a license file; the standard text of the stated license:")
            lines += [ref(t, (TEXTS / f"{t}.txt").read_text(encoding="utf-8")) for t in usable[0]]
        else:
            problems.append(f"{name} {version}: no license file in the crate; add the files of its repository to tools/license-texts/crates/{name}-{version}/")
            continue
        if not p.get("authors") and p.get("repository"):
            lines.append(f"    Repository owner: {p['repository'].rstrip('/').split('/')[-2] if p['repository'].count('/') >= 4 else p['repository']}")
        if NO_UPSTREAM_FILE.get(name) == version and (apache or extra.is_dir()):
            lines.append("    Its repository contains no license file.")
        standard += 1
    lines += [ref(f.relative_to(crate).as_posix(), f.read_text(encoding="utf-8", errors="replace")) for f in inner]
    lines += [ref(f"notice in {rel}", body) for rel, body in headers]
    if any("MPL-2.0" in alt for alt in alts) and not any("MPL-2.0" not in alt for alt in usable):
        mpl.append(f"    {name} {version}: https://crates.io/api/v1/crates/{name}/{version}/download  (repository: {p.get('repository') or 'not stated'})")
    sections.append("\n".join(lines))

# The Rust standard library is linked into the binary as well: its notices come with the toolchain (component rust-docs).
sysroot = Path(subprocess.run(["rustc", "--print", "sysroot"], check=True, capture_output=True, text=True, encoding="utf-8").stdout.strip())
std_notice = sysroot / "share" / "doc" / "rust" / "COPYRIGHT-library.html"
rustc = subprocess.run(["rustc", "-V"], check=True, capture_output=True, text=True, encoding="utf-8").stdout.strip()
if not std_notice.is_file():
    problems.append(f"the notices of the Rust standard library are missing ({std_notice.name}); install the toolchain component rust-docs")

if problems:
    sys.exit("third-party licenses incomplete:\n  " + "\n  ".join(problems))

out = ["Third-party software in brush-cli", "=" * 33, "",
       f"Target: {a.target}. brush-cli links the {len(sections)} crates listed below; their license texts follow the list.",
       "Brush itself is under the Apache License 2.0 (see LICENSE).",
       f"The Rust standard library ({rustc}) is linked in as well; it is under the MIT license or the Apache License 2.0,",
       "and its copyright notices are in RUST-STANDARD-LIBRARY-COPYRIGHT.html next to this file.", ""]
if mpl:
    out += ["Crates under the Mozilla Public License 2.0, used unmodified. Their source code is available at:", *mpl, ""]
out += ["Crates", "-" * 6, "", "\n\n".join(sections), "", "", "License texts", "-" * 13]
for h in order:
    n, body = texts[h]
    out += ["", f"----- text {n} " + "-" * 60, "", body]
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
(Path(a.out).parent / "RUST-STANDARD-LIBRARY-COPYRIGHT.html").write_bytes(std_notice.read_bytes())
Path(a.out).write_text("\n".join(out) + "\n", encoding="utf-8")
print(f"{a.out}: {len(sections)} crates, {len(texts)} different texts, {standard} with the standard text, {len(mpl)} under MPL-2.0")
