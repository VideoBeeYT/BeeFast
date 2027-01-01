#!/usr/bin/env python3
"""Offline repository checks for BeeFast.

No GPU, no CUDA toolkit, and no real build are required. Validates required
files, markdown relative links, ASCII/LF rules, tracked-file hygiene, shell
syntax (Git Bash / bash), Python helper compilation, safe CLI smoke tests
(--help, doctor with mocked/no-GPU env), results-number consistency and
documented quickstart command syntax.

Run:
    python3 tests/check_repo.py
or:
    bash tests/check_repo.sh
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent


class Reporter:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.skipped = 0
        self.failures = []

    def ok(self, name, detail=""):
        self.passed += 1
        print("PASS: %s%s" % (name, (" -- " + detail) if detail else ""))

    def fail(self, name, detail=""):
        self.failed += 1
        self.failures.append((name, detail))
        print("FAIL: %s%s" % (name, (" -- " + detail) if detail else ""))

    def check(self, name, cond, detail=""):
        if cond:
            self.ok(name)
        else:
            self.fail(name, detail)

    def skip(self, name, reason=""):
        self.skipped += 1
        print("SKIP: %s%s" % (name, (" -- " + reason) if reason else ""))


R = Reporter()


def rel(p):
    try:
        return str(Path(p).resolve().relative_to(ROOT)).replace("\\", "/")
    except Exception:
        return str(p)


def read_text(path):
    return Path(path).read_text(encoding="utf-8", errors="replace")


def bash_exe():
    exe = shutil.which("bash")
    if exe:
        return exe
    for cand in (r"C:\Program Files\Git\bin\bash.exe",
                 r"C:\Program Files\Git\usr\bin\bash.exe"):
        if Path(cand).is_file():
            return cand
    return None


def git_exe():
    return shutil.which("git")


def run_cmd(cmd, env=None, timeout=30):
    try:
        p = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True,
                           text=True, errors="replace", timeout=timeout)
        return p.returncode, (p.stdout or ""), (p.stderr or "")
    except subprocess.TimeoutExpired as exc:
        return 124, str(exc.stdout or ""), "timed out after %ss" % timeout
    except Exception as exc:
        return 127, "", str(exc)


# --------------------------------------------------------------------------
# 1. Required files
# --------------------------------------------------------------------------
REQUIRED_FILES = [
    "README.md", "VERSION", "LICENSE", "NOTICE.md", "THIRD_PARTY_NOTICES.md",
    "CMakeLists.txt", "CMakePresets.json", "AGENTS.md",
    "assets/make_beefast_results.py", "assets/beefast-results.png",
    "install.sh", "scripts/beefast",
    "docs/BUILD.md", "docs/RESULTS.md", "docs/QUICKSTART.md",
    "docs/TROUBLESHOOTING.md", "docs/VERSIONS.md", "docs/CLI_AND_ENV.md",
    "docs/PRECISION_MODES.md", "tools/ple_keeper.c", "tools/README.md",
    ".gitignore", ".gitattributes", ".github/workflows/ci.yml",
    "CHANGELOG.md", "SECURITY.md", "CONTRIBUTING.md", "Makefile",
    "tests/check_repo.py", "tests/check_repo.sh",
]
REQUIRED_DIRS = ["src", "assets", "docs", "scripts", "tests"]


def test_required_files():
    for item in REQUIRED_DIRS:
        p = ROOT / item
        R.check("required dir: %s/" % item, p.is_dir())
    for item in REQUIRED_FILES:
        p = ROOT / item
        R.check("required file: %s" % item, p.is_file())


# --------------------------------------------------------------------------
# 2. Markdown relative link/image resolver
# --------------------------------------------------------------------------
def markdown_files():
    files = []
    for name in ("README.md", "AGENTS.md", "CHANGELOG.md", "SECURITY.md", "CONTRIBUTING.md"):
        p = ROOT / name
        if p.is_file():
            files.append(p)
    # Authored docs + tool/asset notes. Upstream benchmarks/prompts/README.md
    # and fork/README.md are vendor snapshots with pre-existing upstream
    # relative links to files not shipped in this fork; they are tracked as
    # upstream-reference gaps in .team/ISSUES.md instead.
    for pattern in ("docs/*.md", "tools/*.md", "assets/*.md"):
        files.extend(sorted(ROOT.glob(pattern)))
    seen, out = set(), []
    for p in files:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            out.append(p)
    return out


def strip_fenced_blocks(text):
    """Yield non-code lines (fenced code blocks removed)."""
    in_fence = False
    fence = ""
    for line in text.splitlines():
        s = line.strip()
        if not in_fence and (s.startswith("```") or s.startswith("~~~")):
            in_fence = True
            fence = s[:3]
            continue
        if in_fence:
            if s.startswith(fence):
                in_fence = False
            continue
        yield line


def extract_md_links(text):
    links = []
    for line in strip_fenced_blocks(text):
        clean = re.sub(r"<!--.*?-->", "", line)
        clean = re.sub(r"`+[^`]*`+", "", clean)
        # Inline links/images including nested [![alt](img)](link).
        for m in re.finditer(r"\]\(\s*(<[^>]+>|[^)\s]+)(?:\s+[\"'][^)]*[\"'])?\s*\)", clean):
            links.append(m.group(1))
        for m in re.finditer(r"<img\b[^>]*\bsrc\s*=\s*[\"']([^\"']+)[\"']", clean, re.I):
            links.append(m.group(1))
        m = re.match(r"^\s*\[[^\]]+\]:\s*(\S+)", clean)
        if m:
            links.append(m.group(1))
        # HTML href links.
        for m in re.finditer(r"<a\b[^>]*\bhref\s*=\s*[\"']([^\"']+)[\"']", clean, re.I):
            links.append(m.group(1))
    return links


def is_external_link(dest):
    if not dest:
        return True
    d = dest.strip()
    if d.startswith("#") or d.startswith("//"):
        return True
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", d):
        return True
    return False


def test_markdown_links():
    all_md = markdown_files()
    R.check("markdown files found", bool(all_md))
    for md in all_md:
        text = read_text(md)
        broken = []
        for raw in extract_md_links(text):
            dest = raw.strip()
            if dest.startswith("<") and dest.endswith(">"):
                dest = dest[1:-1].strip()
            if is_external_link(dest):
                continue
            target = dest.split("#", 1)[0].split("?", 1)[0]
            target = unquote(target).strip()
            if not target:
                continue
            if target.startswith("/"):
                path = ROOT / target.lstrip("/")
            else:
                path = (md.parent / target)
            if not path.exists():
                broken.append("%s -> %s" % (raw, target))
        if broken:
            R.fail("markdown relative links: %s" % rel(md),
                   "; ".join(sorted(set(broken))[:8]))
        else:
            R.ok("markdown relative links: %s (%d)" % (rel(md), len(extract_md_links(text))))

    # Inline repository path references in authored markdown should exist.
    path_re = re.compile(r"^(scripts|tools|docs|assets|tests|benchmarks)/[A-Za-z0-9_.\-/]+$")
    missing_paths = []
    upstream_ref_docs = {"docs/CLI_AND_ENV.md", "docs/PRECISION_MODES.md"}
    for md in all_md:
        if rel(md) in upstream_ref_docs:
            continue  # upstream reference copies kept untouched
        for chunk in re.findall(r"`([^`\n]+)`", read_text(md)):
            tok = chunk.strip().strip(".,;:()")
            if not path_re.match(tok):
                continue
            if any(ch in tok for ch in "<>*?$"):
                continue
            if not (ROOT / tok).exists():
                missing_paths.append("%s -> %s" % (rel(md), tok))
    R.check("inline repo path references exist", not missing_paths,
            "; ".join(sorted(set(missing_paths))[:10]))


# --------------------------------------------------------------------------
# 3. ASCII, LF, no BOM on authored files
# --------------------------------------------------------------------------
def authored_files():
    files = []
    for name in ("README.md", "AGENTS.md", "CHANGELOG.md", "SECURITY.md",
                 "CONTRIBUTING.md", ".gitignore", ".gitattributes", "Makefile",
                 "install.sh", "tests/check_repo.py"):
        p = ROOT / name
        if p.is_file():
            files.append(p)
    for pattern in ("docs/*.md", "scripts/beefast*", "tests/*.sh",
                    "assets/*.py",
                    ".github/workflows/*.yml", ".github/workflows/*.yaml"):
        for p in sorted(ROOT.glob(pattern)):
            if p.is_file():
                files.append(p)
    seen, out = set(), []
    for p in files:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            out.append(p)
    return out


def test_ascii_lf():
    non_ascii, crlf, bom = [], [], []
    utf8_docs = {"README.md", "AGENTS.md"}
    for p in authored_files():
        data = p.read_bytes()
        if rel(p) not in utf8_docs and any(b > 127 for b in data):
            non_ascii.append(rel(p))
        if b"\r" in data:
            crlf.append(rel(p))
        if data.startswith(b"\xef\xbb\xbf"):
            bom.append(rel(p))
    R.check("authored code/config ASCII only (README/AGENTS UTF-8 allowed)", not non_ascii, ", ".join(non_ascii))
    R.check("authored files LF line endings only", not crlf, ", ".join(crlf))
    R.check("authored files no UTF-8 BOM", not bom, ", ".join(bom))
    R.check("authored file list non-empty", bool(authored_files()))


# --------------------------------------------------------------------------
# 4. Secrets scan
# --------------------------------------------------------------------------
HIGH_SECRET_PATTERNS = [
    ("AWS access key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|github_pat_[A-Za-z0-9_]{20,}")),
    ("HuggingFace token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("OpenAI-style key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("private key block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
]
PASSWORD_PATTERN = re.compile(
    r"(?i)\b(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)\b"
    r"\s*[:=]\s*['\"]?([A-Za-z0-9_\-./+]{8,})['\"]?")
PLACEHOLDER_WORDS = ("example", "placeholder", "changeme", "change_me", "your_", "your-",
                     "dummy", "fake", "notasecret", "not_a_secret", "redacted", "xxxx")


def text_files_for_secret_scan():
    files = list(authored_files())
    for pattern in ("scripts/*.sh", "scripts/*.py", "scripts/beefast*",
                    "tools/*.c", "tools/*.h", "tools/*.md", "tests/*.py"):
        for p in sorted(ROOT.glob(pattern)):
            if p.is_file() and p.stat().st_size <= 1_500_000:
                files.append(p)
    seen, out = set(), []
    for p in files:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            out.append(p)
    return out


def test_no_secrets():
    hits = []
    for p in text_files_for_secret_scan():
        text = read_text(p)
        for label, pat in HIGH_SECRET_PATTERNS:
            if pat.search(text):
                hits.append("%s: %s" % (rel(p), label))
        for m in PASSWORD_PATTERN.finditer(text):
            val = m.group(1).lower()
            line = text[:m.start()].count("\n")
            snippet = text.splitlines()[line].lower()
            if any(w in val for w in PLACEHOLDER_WORDS) or any(
                    w in snippet for w in ("example", "placeholder", "changeme", "no secrets")):
                continue
            hits.append("%s:%d: possible hardcoded credential" % (rel(p), line + 1))
    R.check("no obvious secrets/passwords/tokens in authored files", not hits,
            "; ".join(sorted(set(hits))[:10]))


# --------------------------------------------------------------------------
# 5. Tracked file hygiene
# --------------------------------------------------------------------------
FORBIDDEN_EXT = {".gguf", ".ggml", ".bin", ".rom", ".safetensors", ".pyc", ".pyo",
                 ".so", ".dll", ".dylib", ".exe", ".o", ".a", ".fatbin", ".cubin"}
FORBIDDEN_DIR_RE = re.compile(
    r"(?:^|/)(?:build|build-[^/]+|out|cmake-build-[^/]+|__pycache__|\.team|\.cache|"
    r"\.pytest_cache|\.mypy_cache|\.ruff_cache|\.venv|venv)(?:/|$)")
MAX_TRACKED_BYTES = 5 * 1024 * 1024


def tracked_files():
    git = git_exe()
    if git and (ROOT / ".git").exists():
        rc, out, err = run_cmd([git, "ls-files", "-z"], timeout=30)
        if rc == 0:
            return [ROOT / p for p in out.split("\0") if p]
    out = []
    skip_dirs = {".git", ".team", "__pycache__", ".cache", ".pytest_cache",
                 ".mypy_cache", ".ruff_cache", ".venv", "venv", "out"}
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames
                       if d not in skip_dirs and not d.startswith("build")
                       and not d.startswith("cmake-build-")]
        for fn in filenames:
            out.append(Path(dirpath) / fn)
    return out


def test_tracked_hygiene():
    files = tracked_files()
    R.check("tracked file list available", bool(files))
    bad_ext, bad_dir, large, missing = [], [], [], []
    for p in files:
        r = rel(p)
        if not p.exists():
            missing.append(r)
            continue
        if p.suffix.lower() in FORBIDDEN_EXT:
            bad_ext.append(r)
        if FORBIDDEN_DIR_RE.search(r):
            bad_dir.append(r)
        try:
            sz = p.stat().st_size
        except OSError:
            sz = 0
        if sz > MAX_TRACKED_BYTES:
            large.append("%s (%d bytes)" % (r, sz))
    R.check("no tracked model/firmware/binary/build artifacts", not bad_ext, ", ".join(bad_ext[:10]))
    R.check("no tracked build/cache/.team directories", not bad_dir, ", ".join(bad_dir[:10]))
    R.check("no tracked files larger than 5 MiB", not large, ", ".join(large[:10]))
    R.check("tracked files exist on disk", not missing, ", ".join(missing[:10]))

    gi = read_text(ROOT / ".gitignore") if (ROOT / ".gitignore").is_file() else ""
    ga = read_text(ROOT / ".gitattributes") if (ROOT / ".gitattributes").is_file() else ""
    for pat in ("*.gguf", "*.rom", "*.safetensors", "__pycache__/", "*.py[cod]", ".team/", "*.log"):
        R.check(".gitignore covers %s" % pat, pat in gi)
    for pat in ("* text=auto eol=lf", "*.sh text eol=lf", "*.png binary"):
        R.check(".gitattributes covers %s" % pat, pat in ga)


# --------------------------------------------------------------------------
# 6. Shell syntax, Python compile
# --------------------------------------------------------------------------
def test_shell_syntax():
    bash = bash_exe()
    if not bash:
        R.fail("bash available for shell syntax checks", "bash not found")
        return bash
    R.ok("bash available for shell syntax checks", bash)
    targets = []
    if (ROOT / "install.sh").is_file():
        targets.append(ROOT / "install.sh")
    for p in sorted((ROOT / "scripts").glob("beefast*")):
        if p.is_file() and not is_python_script(p):
            targets.append(p)
    for p in sorted((ROOT / "tests").glob("*.sh")):
        if p.is_file():
            targets.append(p)
    if not targets:
        R.fail("shell syntax targets exist", "install.sh, scripts/beefast*, tests/*.sh missing")
        return bash
    for p in targets:
        rc, out, err = run_cmd([bash, "-n", str(p)], timeout=30)
        R.check("bash -n %s" % rel(p), rc == 0, (err or out).strip()[:500])
    return bash


def is_python_script(path):
    p = Path(path)
    if p.suffix.lower() == ".py":
        return True
    try:
        first = p.read_text(encoding="utf-8", errors="replace").splitlines()[0]
    except Exception:
        return False
    return first.startswith("#!") and "python" in first.lower()


def test_python_compile():
    targets = sorted((ROOT / "assets").glob("*.py")) + [ROOT / "tests" / "check_repo.py"]
    seen = set(str(p.resolve()) for p in targets)
    for p in sorted((ROOT / "scripts").glob("beefast*")):
        if p.is_file() and (p.suffix.lower() == ".py" or is_python_script(p)):
            if str(p.resolve()) not in seen:
                seen.add(str(p.resolve()))
                targets.append(p)
    for p in targets:
        if not p.is_file():
            R.fail("python compile %s" % rel(p), "missing")
            continue
        try:
            compile(p.read_text(encoding="utf-8", errors="replace"), str(p), "exec")
            R.ok("python compile %s" % rel(p))
        except SyntaxError as exc:
            R.fail("python compile %s" % rel(p), str(exc))


# --------------------------------------------------------------------------
# 7. Runtime CLI smoke tests (safe mocked env, no GPU)
# --------------------------------------------------------------------------
def script_command(path, *args):
    p = Path(path)
    if is_python_script(p):
        return [sys.executable, str(p)] + list(args)
    bash = bash_exe()
    if bash:
        return [bash, str(p)] + list(args)
    return [str(p)] + list(args)


def safe_env():
    env = os.environ.copy()
    tmp_home = tempfile.mkdtemp(prefix="beefast-check-home-")
    env.update({
        "CUDA_VISIBLE_DEVICES": "",
        "NVIDIA_VISIBLE_DEVICES": "",
        "BEEFAST_NO_GPU": "1",
        "BEEFAST_MOCK": "1",
        "BEEFAST_DRY_RUN": "1",
        "BEEFAST_SAFE": "1",
        "VX_CPU_ISA": "scalar",
        "VX_AUTO_VRAM_PLAN": "0",
        "HOME": tmp_home,
        "USERPROFILE": tmp_home,
        "XDG_CONFIG_HOME": os.path.join(tmp_home, ".config"),
        "XDG_CACHE_HOME": os.path.join(tmp_home, ".cache"),
        "XDG_STATE_HOME": os.path.join(tmp_home, ".local", "state"),
        "XDG_DATA_HOME": os.path.join(tmp_home, ".local", "share"),
    })
    return env, tmp_home


def test_cli_smoke(bash):
    install = ROOT / "install.sh"
    if install.is_file():
        if bash:
            rc, out, err = run_cmd([bash, str(install), "--help"], timeout=30)
            combined = out + err
            R.check("install.sh --help exits 0", rc == 0, "rc=%s %s" % (rc, combined[-400:]))
            R.check("install.sh --help prints usage",
                    len(combined.strip()) > 0 and ("usage" in combined.lower() or "--help" in combined),
                    combined[:300])
            R.check("install.sh --help has no traceback", "Traceback (most recent call last)" not in combined)
        else:
            R.fail("install.sh --help", "bash not found")
    else:
        R.fail("install.sh --help", "install.sh missing")

    cli = ROOT / "scripts" / "beefast"
    help_text = ""
    if cli.is_file():
        rc, out, err = run_cmd(script_command(cli, "--help"), timeout=30)
        help_text = out + err
        R.check("scripts/beefast --help exits 0", rc == 0, "rc=%s %s" % (rc, help_text[-400:]))
        R.check("scripts/beefast --help prints non-empty help", len(help_text.strip()) > 0, help_text[:300])
        R.check("scripts/beefast --help has no traceback",
                "Traceback (most recent call last)" not in help_text)

        env, tmp_home = safe_env()
        try:
            rc, out, err = run_cmd(script_command(cli, "doctor"), env=env, timeout=45)
        finally:
            shutil.rmtree(tmp_home, ignore_errors=True)
        combined = out + err
        R.check("scripts/beefast doctor no-GPU env does not crash",
                rc in (0, 1, 2) and "Traceback (most recent call last)" not in combined,
                "rc=%s %s" % (rc, combined[-500:]))
        R.check("scripts/beefast doctor prints diagnostic text", len(combined.strip()) > 0,
                combined[:200])
    else:
        R.fail("scripts/beefast --help", "scripts/beefast missing")
        R.fail("scripts/beefast doctor", "scripts/beefast missing")
    return help_text


# --------------------------------------------------------------------------
# 8. Results-number consistency / V100S status
# --------------------------------------------------------------------------
def norm(text):
    t = re.sub(r"[*_`]", "", text)
    return re.sub(r"\s+", " ", t)


def test_results_consistency():
    readme = norm(read_text(ROOT / "README.md")) if (ROOT / "README.md").is_file() else ""
    results = norm(read_text(ROOT / "docs" / "RESULTS.md")) if (ROOT / "docs" / "RESULTS.md").is_file() else ""
    gen_path = ROOT / "assets" / "make_beefast_results.py"
    gen = norm(read_text(gen_path)) if gen_path.is_file() else ""

    common_required = ["6,055", "0.676", "403.8", "422.1", "9.68", "121 ms",
                       "6,500", "6,000", "500", "+200", "+100"]
    for label, text in (("README.md", readme), ("docs/RESULTS.md", results)):
        for token in common_required:
            R.check("%s has results token %r" % (label, token), token in text)
        R.check("%s says targets are not yet reached" % label,
                "not yet reached" in text.lower())
        R.check("%s states V100S is untested" % label,
                "v100s" in text.lower() and "untested" in text.lower())
        R.check("%s has GPU0 +200 / GPU1 +200 offsets" % label,
                "gpu0 +200" in text.lower() and "gpu1 +200" in text.lower())
    for token in ("8,148", "0.503", "403.8", "422.1", "9.68", "121 ms", "+200", "6,000", "6,500", "500"):
        R.check("image generator has results token %r" % token, token in gen)
    R.check("image generator labels targets as targets",
            "target 6,500" in gen.lower() and "target 500" in gen.lower())
    R.check("README links the results image",
            "assets/beefast-results.png" in read_text(ROOT / "README.md"))

    ver = read_text(ROOT / "VERSION").strip() if (ROOT / "VERSION").is_file() else ""
    R.check("VERSION is semver", bool(re.match(r"^\d+\.\d+\.\d+$", ver)), ver)
    R.check("scripts/beefast reads VERSION file", "VERSION" in read_text(ROOT / "scripts" / "beefast"))
    R.check("CHANGELOG has current version entry", ("## " + ver) in read_text(ROOT / "CHANGELOG.md"))
    R.check("docs/VERSIONS.md exists and mentions current version", (ROOT / "docs" / "VERSIONS.md").is_file() and ("v" + ver) in read_text(ROOT / "docs" / "VERSIONS.md"))
    R.check("README mentions current version", ("v" + ver) in read_text(ROOT / "README.md"))


# --------------------------------------------------------------------------
# 9. Quickstart CLI syntax matches docs
# --------------------------------------------------------------------------
STOP_CMD_WORDS = {"and", "or", "for", "with", "from", "the", "a", "an", "to", "is", "are",
                  "if", "then", "when", "via", "on", "in", "of", "as", "by", "it", "this"}


def code_chunks(text):
    chunks = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("```") or s.startswith("~~~"):
            fence = s[:3]
            i += 1
            buf = []
            while i < len(lines) and not lines[i].strip().startswith(fence):
                line = lines[i]
                while line.rstrip().endswith("\\") and i + 1 < len(lines):
                    line = line.rstrip()[:-1] + " " + lines[i + 1].strip()
                    i += 1
                buf.append(line)
                i += 1
            chunks.append(("fence", "\n".join(buf)))
        i += 1
    for m in re.finditer(r"`([^`\n]+)`", text):
        chunks.append(("inline", m.group(1)))
    return chunks


def extract_documented_cli():
    docs = []
    for name in ("README.md", "AGENTS.md"):
        p = ROOT / name
        if p.is_file():
            docs.append(p)
    docs.extend(sorted((ROOT / "docs").glob("*.md")))
    beefast_cmds, install_flags = set(), set()
    for doc in docs:
        text = read_text(doc)
        for kind, chunk in code_chunks(text):
            for raw_line in chunk.splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if kind == "inline":
                    if not re.match(r"^(?:sudo\s+)?(?:\./)?(?:scripts/beefast|install\.sh)\b", line):
                        continue
                line = re.sub(r"^\$\s+", "", line)
                line = re.sub(r"^(?:sudo\s+)?(?:(?:bash|sh)\s+)?", "", line)
                m = re.match(r"^(?:\./)?(?:scripts/)?beefast\b(.*)$", line)
                if m:
                    toks = [t.strip("'\"") for t in m.group(1).split()]
                    if toks:
                        tok = toks[0]
                        if tok.startswith("-"):
                            if re.match(r"^--?[a-z0-9][a-z0-9-]*$", tok):
                                beefast_cmds.add(tok)
                        elif re.match(r"^[a-z][a-z0-9_-]*$", tok) and tok not in STOP_CMD_WORDS:
                            beefast_cmds.add(tok)
                m = re.match(r"^(?:\./)?install\.sh\b(.*)$", line)
                if m:
                    for flag in re.findall(r"--[a-z0-9][a-z0-9-]*", m.group(1)):
                        install_flags.add(flag)
    return beefast_cmds, install_flags


def test_quickstart_cli(help_text):
    beefast_cmds, install_flags = extract_documented_cli()
    cli = ROOT / "scripts" / "beefast"
    cli_text = read_text(cli) if cli.is_file() else ""
    combined_cli = help_text + "\n" + cli_text
    R.check("quickstart documents at least one beefast command", bool(beefast_cmds),
            "none extracted")
    for tok in sorted(beefast_cmds):
        if tok.startswith("-"):
            ok = tok in combined_cli
        else:
            ok = re.search(r"(?<![A-Za-z0-9_-])%s(?![A-Za-z0-9_-])" % re.escape(tok),
                           combined_cli) is not None
        R.check("documented beefast command %r exists" % tok, ok)
    inst = ROOT / "install.sh"
    inst_text = read_text(inst) if inst.is_file() else ""
    for flag in sorted(install_flags):
        R.check("documented install.sh flag %s exists" % flag, flag in inst_text)
    if inst.is_file():
        R.check("install.sh supports --help", "--help" in inst_text or "-h" in inst_text)


# --------------------------------------------------------------------------
# 10. CI workflow / packaging sanity
# --------------------------------------------------------------------------
def test_packaging():
    ci = ROOT / ".github" / "workflows" / "ci.yml"
    if ci.is_file():
        text = read_text(ci)
        for token in ("ubuntu", "tests/check_repo.sh", "pull_request"):
            R.check("ci.yml contains %s" % token, token in text or token in text.lower())
        R.check("ci.yml has no CUDA build job",
                "nvcc" not in text.lower()
                and "cuda" not in text.lower().replace("no cuda", "").replace("vx_cuda=off", ""))
    readme = read_text(ROOT / "README.md") if (ROOT / "README.md").is_file() else ""
    for name in ("CHANGELOG.md", "SECURITY.md", "CONTRIBUTING.md"):
        p = ROOT / name
        R.check("%s is non-empty" % name, p.is_file() and len(read_text(p).strip()) > 50)
    R.check("README mentions 0.1.0 changelog or changelog exists",
            (ROOT / "CHANGELOG.md").is_file() and "0.1.0" in read_text(ROOT / "CHANGELOG.md"))
    # Ensure docs do not link a nonexistent companion repo mistake.
    R.check("README has no placeholder TODO markers",
            "TODO" not in readme and "TBD" not in readme)


def main():
    print("== BeeFast offline repo checks ==")
    print("repo: %s" % ROOT)
    test_required_files()
    test_markdown_links()
    test_ascii_lf()
    test_no_secrets()
    test_tracked_hygiene()
    bash = test_shell_syntax()
    test_python_compile()
    help_text = test_cli_smoke(bash)
    test_results_consistency()
    test_quickstart_cli(help_text)
    test_packaging()
    print("\n%d passed, %d failed, %d skipped" % (R.passed, R.failed, R.skipped))
    if R.failures:
        print("FAILURES:")
        for name, detail in R.failures:
            print("  - %s%s" % (name, (": " + detail) if detail else ""))
        return 1
    print("ALL REPO CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
