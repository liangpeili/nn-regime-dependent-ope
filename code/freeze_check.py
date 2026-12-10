#!/usr/bin/env python3
"""Atomic freeze gate for a paper project (reference implementation: P1 SCIS).

One command answers "is the current candidate internally consistent?" before
anyone writes "fixed / done / submission-ready".  It replaces the error-prone
manual loop of refreshing PDF -> submission -> tar -> MANIFEST -> docs hashes.

    python code/freeze_check.py                 # full check + write results/p1-scis/FREEZE.md
    python code/freeze_check.py --emit         # print the current object hash table
    python code/freeze_check.py --no-write     # check only, do not write FREEZE.md

Hard failures exit 1; WARN items are printed but do not block (they are the
remaining process gates, e.g. the independent full-page review).

See docs/submission-preflight-checklist.md §10.5 and docs/agent-workflow.md §十一.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
import pymupdf
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# label (as written in the freeze table) -> real path
OBJECTS = {
    "paper/main-scis.md": "paper/main-scis.md",
    "paper/latex/scis/main-scis.tex": "paper/latex/scis/main-scis.tex",
    "paper/latex/scis/main-scis-supp.tex": "paper/latex/scis/main-scis-supp.tex",
    "results/p1-scis/main/main-scis.pdf": "results/p1-scis/main/main-scis.pdf",
    "results/p1-scis/supp/main-scis-supp.pdf": "results/p1-scis/supp/main-scis-supp.pdf",
    "scis-source.tar.gz": "results/p1-scis/submission/scis-source.tar.gz",
    "MANIFEST.sha256": "results/p1-scis/submission/MANIFEST.sha256",
}
# The freeze table sometimes uses human-readable labels instead of paths.
LABEL_ALIASES = {
    "主稿 PDF": "results/p1-scis/main/main-scis.pdf",
    "补充 PDF": "results/p1-scis/supp/main-scis-supp.pdf",
}
FREEZE_TABLE_DOC = "paper/reviews/scis-v07-fix-author-precheck-2026-11-24.md"
ALARM_REGISTER = "paper/reviews/figure-alarm-register.md"
VENUE_BEHAVIOR = "paper/venue-behavior.md"
AUTHOR_CONFIRMATION = "paper/reviews/author-confirmation-2026-11-26.md"
STATUS_DOCS = [
    "README.md",
    "paper/m7-typeset.md",
    FREEZE_TABLE_DOC,
    "drafts/submission-checklist-scis.md",
    "results/p1-scis/submission/README.md",
    "results/p1-scis/submission/submission-checklist-scis.md",
]
DELIVERED_FIGURES = [
    "paper/figures/scis/fig0-observation-boundary.pdf",
    "paper/figures/scis/fig3-l0-coverage.pdf",
    "paper/figures/scis/fig4-l1-boundary.pdf",
    "paper/figures/scis/fig5-l2-branches.pdf",
    "paper/figures/scis/fig6-l3-h.pdf",
    "paper/figures/scis/fig7-general-pomdp.pdf",
]
LOG_GATES = [
    "LaTeX Error", "Overfull \\hbox", "Overfull \\vbox", "Underfull \\hbox",
    "undefined", "Missing character", "multiply defined", "Float too large",
    "duplicate destination", "pdfTeX warning (dest)", "Underfull \\vbox",
]

results: list[tuple[str, str, str]] = []   # (level, name, detail)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(cmd: list[str], cwd: Path | None = None) -> str:
    return subprocess.run(cmd, cwd=cwd or ROOT, capture_output=True, text=True).stdout


def add(level: str, name: str, detail: str = "") -> None:
    results.append((level, name, detail))


def check_freeze_table() -> dict[str, str]:
    """Parse the freeze table and verify every declared hash is current."""
    doc = (ROOT / FREEZE_TABLE_DOC).read_text()
    section = doc.split("## 冻结对象", 1)[-1].split("## ", 1)[0]
    rows = re.findall(r"^\|\s*`?([^`|]+)`?\s*\|[^|]*\|\s*`([0-9a-f]{64})`\s*\|",
                      section, flags=re.M)
    declared: dict[str, str] = {}
    for label, h in rows:
        label = label.strip()
        path = OBJECTS.get(label) or LABEL_ALIASES.get(label)
        if path:
            declared[path] = h
        else:
            add("WARN", "freeze table extra row", f"label {label!r} not mapped to an object")
    actual = {}
    for label, path in OBJECTS.items():
        p = ROOT / path
        if not p.exists():
            add("FAIL", f"freeze table: {label}", "file missing")
            continue
        actual[path] = sha(p)
        if path not in declared:
            add("FAIL", f"freeze table: {label}", "not declared in freeze table")
        elif declared[path] != sha(p):
            add("FAIL", f"freeze table: {label}",
                f"declared {declared[path][:16]} != actual {sha(p)[:16]}")
    if len(declared) == len(OBJECTS) and all(
        declared.get(p) == actual.get(p) for p in OBJECTS.values()
    ):
        add("PASS", "freeze table", f"{len(OBJECTS)} objects byte-exact")
    return actual


def check_manifest() -> None:
    sub = ROOT / "results/p1-scis/submission"
    out = subprocess.run(["sha256sum", "-c", "MANIFEST.sha256"], cwd=sub,
                         capture_output=True, text=True)
    ok = out.stdout.count(": OK")
    bad = [l for l in out.stdout.splitlines() if not l.endswith(": OK")]
    if out.returncode == 0 and not bad:
        add("PASS", "MANIFEST", f"{ok}/11 OK")
    else:
        add("FAIL", "MANIFEST", f"{ok} OK; bad={bad[:3]}")


def check_copies() -> None:
    sub = ROOT / "results/p1-scis/submission"
    pairs = [
        (ROOT / "results/p1-scis/main/main-scis.pdf", sub / "main-scis.pdf"),
        (ROOT / "results/p1-scis/supp/main-scis-supp.pdf", sub / "main-scis-supp.pdf"),
    ]
    for f in sorted(sub.glob("*.md")):
        d = ROOT / "drafts" / f.name
        if d.exists():
            pairs.append((d, f))
    bad = [f"{a.relative_to(ROOT)} != {b.relative_to(ROOT)}"
           for a, b in pairs if not a.exists() or not b.exists() or sha(a) != sha(b)]
    if bad:
        add("FAIL", "primary == copies", "; ".join(bad[:4]))
    else:
        add("PASS", "primary == copies", f"{len(pairs)} pairs byte-identical")


def check_mechanical() -> None:
    for tag, log, pdf, pages in [
        ("main", "results/p1-scis/main/main-scis.log",
         "results/p1-scis/main/main-scis.pdf", 16),
        ("supp", "results/p1-scis/supp/main-scis-supp.log",
         # 37 -> 38: §10.4 written decision 2026-11-24 (V07-I01 float barriers
         # flush B1-B9 and pin the [H] notation table; main stays 16 pages,
         # no new >50%-blank page).  Allowed, recorded in m7 §7.57.
         "results/p1-scis/supp/main-scis-supp.pdf", 38),
    ]:
        p = ROOT / log
        if not p.exists():
            add("FAIL", f"{tag} log", "missing")
            continue
        text = p.read_text()
        found = [g for g in LOG_GATES if g in text]
        info = run(["pdfinfo", str(ROOT / pdf)])
        m = re.search(r"Pages:\s+(\d+)", info)
        n = int(m.group(1)) if m else -1
        fonts = run(["pdffonts", str(ROOT / pdf)])
        type3 = fonts.lower().count("type 3")
        body = run(["pdftotext", str(ROOT / pdf), "-"])
        audit = len(re.findall(r"AUDIT|\?\?", body))
        if found or n != pages or type3 or audit:
            add("FAIL", f"{tag} mechanical",
                f"log_gates={found} pages={n}(want {pages}) Type3={type3} AUDIT/??={audit}")
        else:
            add("PASS", f"{tag} mechanical",
                f"pages={n} log gates 0, Type3=0, AUDIT/??=0")


def check_audit() -> None:
    out = run([sys.executable, str(ROOT / "code/audit_numbers.py")])
    match = re.search(r"checked (\d+) ok (\d+) bad 0", out)
    if match and int(match.group(1)) == int(match.group(2)):
        add("PASS", "numeric audit", f"{match.group(1)}/{match.group(1)} + provenance checks")
    else:
        add("FAIL", "numeric audit", out.strip().splitlines()[-1] if out.strip() else "no output")


def check_alarms() -> None:
    reg = ROOT / ALARM_REGISTER
    if not reg.exists():
        add("FAIL", "alarm register", f"{ALARM_REGISTER} missing")
        return
    st = run([sys.executable, str(ROOT / "code/check_figure_layout.py"), "--self-test"])
    if "self-test PASS" not in st:
        add("FAIL", "detector self-test", st.strip().splitlines()[-1] if st.strip() else "")
    else:
        add("PASS", "detector self-test", "4/4 controls")
    figs = [str(ROOT / f) for f in DELIVERED_FIGURES]
    out = run([sys.executable, str(ROOT / "code/check_figure_layout.py"), *figs])
    alarms = len([l for l in out.splitlines()
                  if re.match(r"\s+(TEXT-ON-INK|TEXT-OUTSIDE-FRAME|OVERLAP|OUTSIDE-PAGE|BORDER-INK)", l)])
    registered = len(re.findall(r"^\|\s*A-\d+.*CLOSED（例外）", reg.read_text(), flags=re.M))
    open_items = len(re.findall(r"^\|\s*A-\d+.*\|\s*OPEN", reg.read_text(), flags=re.M))
    if alarms != registered or open_items:
        add("FAIL", "alarm closure",
            f"live alarms={alarms} registered exceptions={registered} OPEN={open_items}")
    else:
        add("PASS", "alarm closure",
            f"{alarms} live alarms all registered as written exceptions in {ALARM_REGISTER}")


def check_venue_items() -> None:
    tex = (ROOT / "paper/latex/scis/main-scis.tex").read_text()
    m = re.search(r"\\keywords\{([^}]*)\}", tex)
    n = len([k for k in m.group(1).split(",") if k.strip()]) if m else -1
    if not 3 <= n <= 5:
        add("FAIL", "keywords 3-5", f"found {n}")
    else:
        add("PASS", "keywords 3-5", f"{n} keywords")
    empty = re.findall(r"\\(DOI|ArtNo|Year|Month|Vol|No)\{\}", tex)
    if len(empty) < 6:
        add("WARN", "placeholders", f"only {len(empty)}/6 citation fields cleared")
    else:
        add("PASS", "placeholders", "DOI/ArtNo/Year/Month/Vol/No cleared")
    if not (ROOT / VENUE_BEHAVIOR).exists():
        add("WARN", "venue behavior", f"{VENUE_BEHAVIOR} missing (template placeholders not documented)")
    else:
        add("PASS", "venue behavior", f"{VENUE_BEHAVIOR} present")


def check_doc_hashes(actual: dict[str, str]) -> None:
    current = set(actual.values())
    stale = []
    for rel in STATUS_DOCS:
        p = ROOT / rel
        if not p.exists():
            continue
        for h in re.findall(r"[0-9a-f]{64}", p.read_text()):
            if h not in current:
                stale.append(f"{rel}:{h[:12]}")
    add("WARN" if stale else "PASS", "doc hash scan",
        f"{len(stale)} non-current 64-hex values (historical records are legal; "
        f"verify none is a stale CURRENT hash): {', '.join(stale[:6])}"
        if stale else "all 64-hex values match current objects")


def check_font_consistency() -> None:
    """Cross-figure font family / size hierarchy gate (§10.9).

    Delivered data figures must use one Times New Roman hierarchy:
    8.0 pt ticks, 8.5 pt bold panel titles, 9.0 pt legends/data labels.
    STIX/mathtext is allowed only for genuine math variables (registered in
    figure-alarm-register.md); ordinary words and punctuation must not mix
    font families.  A single extra size (e.g. the old 9.5 pt Figure 3 label)
    is a hard FAIL.
    """
    allowed = {8.0, 8.5, 9.0}
    bad, stix = [], []
    for rel in DELIVERED_FIGURES[1:]:          # fig0 is a concept figure (11 pt)
        page = pymupdf.open(ROOT / rel)[0]
        for b in page.get_text("dict")["blocks"]:
            if b["type"] != 0:
                continue
            for line in b["lines"]:
                for sp in line["spans"]:
                    t = sp["text"].strip()
                    if not t:
                        continue
                    font, size = sp["font"], round(sp["size"], 1)
                    if font.startswith("TimesNewRoman") and size not in allowed:
                        bad.append(f"{Path(rel).name}: {font} {size}pt {t[:24]!r}")
                    if font.startswith("STIX"):
                        stix.append(f"{Path(rel).name}:{t[:12]}")
    if bad:
        add("FAIL", "figure font consistency", "; ".join(bad[:4]))
    else:
        add("PASS", "figure font consistency",
            "all Times text in {8.0, 8.5, 9.0} pt across delivered data figures")
    if stix:
        add("WARN", "math-font usage",
            f"STIX spans (math variables, must be registered): {len(stix)} e.g. {stix[:3]}")


def check_independent_review() -> None:
    """Track the §十一 independent full-page review; never treat it as a PASS."""
    # Current-object reviews (2026-11-26): D2-main covers the 16-page main
    # manuscript + 6 figures; D2-supp2 covers the rebuilt 38-page supplement.
    # A report is only accepted for the object whose full SHA256 it records.
    d2main = ROOT / "paper/reviews/scis-v12-fd1-independent-gateD2main-2026-11-26.md"
    d2supp = ROOT / "paper/reviews/scis-v12-fd2s-independent-gateD2supp2-2026-11-26.md"
    now_main = sha(ROOT / "results/p1-scis/main/main-scis.pdf")
    now_supp = sha(ROOT / "results/p1-scis/supp/main-scis-supp.pdf")
    if d2main.exists() and d2supp.exists():
        t_main = d2main.read_text()
        t_supp = d2supp.read_text()
        if (now_main in t_main and now_supp in t_supp
                and "reviewer=opencode" in t_main and "reviewer=opencode" in t_supp
                and "PASS" in t_main and "PASS" in t_supp):
            detail = ("D2-main + D2-supp2 (opencode/hy4, new read-only sessions) "
                      "cover the CURRENT objects: main 16 pages + 6 figures, "
                      "supplement 38 pages; scope-limited PASS, 0 unclosed BLOCKER/MAJOR.")
            ac = ROOT / AUTHOR_CONFIRMATION
            if (ac.exists() and now_main in ac.read_text()
                    and now_supp in ac.read_text()):
                detail += (" Author eyeball confirmation recorded for the current "
                           "PDFs + SHA256.")
            else:
                detail += " Author eyeball confirmation still pending."
            detail += " NOT submission-ready."
            add("WARN", "independent full-page review", detail)
            return
    r10 = ROOT / "drafts/review-2026-11-24-scis-v10-declaration-and-main.md"
    if r10.exists():
        # §九 / §十一: r10 (Kimi new session, 54 pages + 6 figures, 300 dpi
        # native + finished pages) reviewed the 27ce6f2f build; its official
        # verdict is NOT PASS (R10-I01/M01/M03). Any later main-PDF change
        # makes it stale and requires a FRESH review.
        r10_main = "27ce6f2f3d60344c79653ec2b02ef277f60d43c48d8ce7885faec898421e890f"
        now_main = sha(ROOT / "results/p1-scis/main/main-scis.pdf")
        if now_main != r10_main:
            add("WARN", "independent full-page review",
                "r10 NOT PASS (R10-I01/M01/M03; see `drafts/review-2026-11-24-scis-v10-declaration-and-main.md`) is STALE: main PDF changed after r10. §十一 requires a FRESH new-session full-page review; author eyeball confirmation still pending.")
        else:
            add("WARN", "independent full-page review",
                "r10 NOT PASS record for its own build — see the r10 report.")
    r11 = ROOT / "drafts/review-2026-11-24-scis-v11-declaration-and-main.md"
    if r11.exists():
        # r11 (Kimi new session, 54 pages + 6 figures + declaration) reviewed
        # the 6a2ed6d8 build and closed the r10 issues (R11-I01/M01/M02/M03).
        r11_main = "6a2ed6d891e4f91845be8b6a51fac8ccdb95197464f5ef2c1c9a675d0203fcd4"
        now_main = sha(ROOT / "results/p1-scis/main/main-scis.pdf")
        if now_main != r11_main:
            add("WARN", "independent full-page review",
                "r11 PASS (visual/font/info-design + narrative-orientation + focused claim-boundary scope + declaration scope) is STALE: main PDF changed after r11. §十一 requires a FRESH new-session full-page review; author eyeball confirmation still pending.")
        else:
            add("WARN", "independent full-page review",
                "r11 (Kimi new-session) review of the CURRENT build: PASS limited to independent visual/font/info-design + narrative-orientation + focused claim-boundary scope + AI-declaration scope; 54 pages + 6 figures read page-by-page, 0 unclosed BLOCKER/MAJOR/MINOR, both groups CLOSED (scope-limited); author eyeball confirmation of current PDF + SHA256 still pending. NOT submission-ready.")
    else:
        add("WARN", "independent full-page review",
            "NOT DONE — no new-session read-only full-page review of the current build")


def emit_table(actual: dict[str, str]) -> str:
    lines = ["| Object | SHA256 |", "|---|---|"]
    for label, path in OBJECTS.items():
        lines.append(f"| `{label}` | `{actual.get(path, 'MISSING')}` |")
    return "\n".join(lines)


NN_BUILD = ROOT / "results/build/nn-v14-2026-12-10"
NN_OBJECTS = {
    "paper/main-nn.md": ROOT / "paper/main-nn.md",
    "paper/latex/nn/main-nn.tex": ROOT / "paper/latex/nn/main-nn.tex",
    "paper/latex/nn/main-nn-supp.tex": ROOT / "paper/latex/nn/main-nn-supp.tex",
    "main PDF": NN_BUILD / "main/main-nn.pdf",
    "supp PDF": NN_BUILD / "supp/main-nn-supp.pdf",
    "main log": NN_BUILD / "main/main-nn.log",
    "supp log": NN_BUILD / "supp/main-nn-supp.log",
}
NN_FIGURES = sorted((ROOT / "paper/figures/nn").glob("fig*.pdf"))


def nn_log_problems(text: str) -> list[str]:
    patterns = {
        "error": r"(?im)^!|LaTeX Error",
        "overfull": r"(?i)Overfull \\[hv]box",
        "underfull": r"(?i)Underfull \\[hv]box",
        "warning": r"(?im)^\s*(?:LaTeX|Package(?!:)|pdfTeX|natbib|rerunfilecheck|caption|bibtex).*warning|^\s*Warning--",
        "undefined": r"(?i)undefined",
    }
    return [name for name, pattern in patterns.items() if re.search(pattern, text)]


def nn_pdf_text_problems(text: str) -> list[str]:
    problems = []
    for token in ("??", "AUDIT", "..", "Table B12: *"):
        if token in text:
            problems.append(repr(token))
    captions = re.findall(r"(?m)^\s*Table ([A-Z]?\d+):", text)
    duplicates = sorted({number for number in captions if captions.count(number) > 1})
    if duplicates:
        problems.append(f"duplicate table captions {duplicates}")
    return problems


def nn_font_problems(text: str) -> list[str]:
    problems = []
    for line in text.splitlines()[2:]:
        tokens = line.split()
        if len(tokens) < 6:
            continue
        if "Type 3" in line:
            problems.append("Type 3")
        if tokens[-5].lower() != "yes":
            problems.append(f"unembedded {tokens[0]}")
    return sorted(set(problems))


def nn_appendix_namespace_problems(texts: list[str]) -> list[str]:
    problems = []
    eq_tags: list[str] = []
    thm_ids: list[str] = []
    prefixed_ids: list[str] = []
    full_labels: list[str] = []
    for text in texts:
        eq_tags.extend(re.findall(r"\\a[A-Za-z]+fixedtag\{([^}]+)\}", text))
        for kind, ident in re.findall(
            r"\\newtheorem\*\{[^}]+\}\{(Theorem|Proposition|Lemma|Corollary|Definition|Remark)\s+([^}]+)\}",
            text,
        ):
            ident = ident.strip()
            thm_ids.append(ident)
            full_labels.append(f"{kind} {ident}")
            if re.match(r"^A\d+\.", ident):
                prefixed_ids.append(ident)
    dup_eq = sorted({t for t in eq_tags if eq_tags.count(t) > 1})
    dup_prefixed = sorted({t for t in prefixed_ids if prefixed_ids.count(t) > 1})
    dup_full = sorted({t for t in full_labels if full_labels.count(t) > 1})
    overlap = sorted(set(eq_tags) & set(thm_ids))
    if dup_eq:
        problems.append(f"duplicate eq tags {dup_eq}")
    if dup_prefixed:
        problems.append(f"duplicate prefixed theorem ids {dup_prefixed}")
    if dup_full:
        problems.append(f"duplicate theorem labels {dup_full}")
    if overlap:
        problems.append(f"eq/theorem namespace collisions {overlap}")
    return problems


def nn_supp_table_order_problems(text: str) -> list[str]:
    found = re.findall(r"(?m)^\s*Table (B\d+):", text)
    expected = [f"B{i}" for i in range(1, 18)]
    if found != expected:
        return [f"rendered order {found} != expected B1..B17"]
    return []


def nn_command(cmd: list[str]) -> tuple[int, str]:
    completed = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return completed.returncode, completed.stdout + completed.stderr


def nn_self_test() -> bool:
    bad_log = "! synthetic error\nOverfull \\hbox (1pt too wide)\nPackage x Warning: bad\nUndefined control sequence"
    good = not nn_log_problems("")
    positive = nn_log_problems(bad_log) == ["error", "overfull", "warning", "undefined"]
    text_positive = nn_pdf_text_problems("Table B12: *\nTable B12: L2\nTable B12: L2\nfoo..")
    font_positive = nn_font_problems("name type encoding emb sub uni object ID\n" + "-" * 20 + "\nX Type 3 Custom no no no 1 0")
    ns_positive = nn_appendix_namespace_problems([
        r"\newtheorem*{p1}{Lemma A2.2}\newtheorem*{p2}{Proposition A2.2}\aIIfixedtag{A2.2}"
    ])
    order_positive = nn_supp_table_order_problems("Table B1: x\nTable B7: y\nTable B6: z\n")
    print(f"[{'PASS' if good else 'FAIL'}] NN freeze negative control: empty log has zero alarms")
    print(f"[{'PASS' if positive else 'FAIL'}] NN freeze positive control: log detector catches error/overfull/warning/undefined")
    print(f"[{'PASS' if text_positive else 'FAIL'}] NN freeze positive control: PDF text catches duplicate B12/star/double period")
    print(f"[{'PASS' if font_positive else 'FAIL'}] NN freeze positive control: font detector catches Type 3/unembedded")
    print(f"[{'PASS' if ns_positive else 'FAIL'}] NN freeze positive control: namespace detector catches eq/theorem collisions")
    print(f"[{'PASS' if order_positive else 'FAIL'}] NN freeze positive control: table-order detector catches B7-before-B6 swap")
    return good and positive and bool(text_positive) and bool(font_positive) and bool(ns_positive) and bool(order_positive)


def check_nn(no_write: bool = False) -> int:
    results = []
    local_results = globals()["results"]
    local_results.clear()
    for label, path in NN_OBJECTS.items():
        add("PASS" if path.is_file() and path.stat().st_size else "FAIL", f"NN object: {label}",
            f"sha256={sha(path)[:16]}" if path.is_file() else "missing")
    for tag in ("main", "supp"):
        pdf = NN_BUILD / tag / ("main-nn.pdf" if tag == "main" else "main-nn-supp.pdf")
        log = pdf.with_suffix(".log")
        if log.is_file():
            problems = nn_log_problems(log.read_text(errors="replace"))
            add("FAIL" if problems else "PASS", f"NN {tag} log", ", ".join(problems) or "0 error/overfull/underfull/warning/undefined")
        if pdf.is_file():
            code, info = nn_command(["pdfinfo", str(pdf)])
            match = re.search(r"Pages:\s+(\d+)", info)
            pages = int(match.group(1)) if match else 0
            page_dir = NN_BUILD / "pages" / tag
            pngs = sorted(page_dir.glob("p-*.png"))
            add("FAIL" if code or not pages or len(pngs) != pages else "PASS",
                f"NN {tag} 300 dpi pages", f"PDF={pages}, PNG={len(pngs)}")
            code, fonts = nn_command(["pdffonts", str(pdf)])
            font_problems = nn_font_problems(fonts)
            add("FAIL" if code or font_problems else "PASS", f"NN {tag} fonts",
                "; ".join(font_problems) or "0 Type 3 / 0 unembedded")
            code, body = nn_command(["pdftotext", "-layout", str(pdf), "-"])
            text_problems = nn_pdf_text_problems(body)
            add("FAIL" if code or text_problems else "PASS", f"NN {tag} PDF text",
                "; ".join(text_problems) or "0 ??/AUDIT/../duplicate captions/Table B12: *")
            if tag == "supp":
                order_problems = nn_supp_table_order_problems(body)
                add("FAIL" if code or order_problems else "PASS", "NN supp table order",
                    "; ".join(order_problems) or "strict B1..B17 document order")
    for name, cmd in [
        ("audit_numbers", [sys.executable, str(ROOT / "code/audit_numbers.py")]),
        ("audit_routeA_numbers", [sys.executable, str(ROOT / "code/audit_routeA_numbers.py")]),
        ("figure layout", [sys.executable, str(ROOT / "code/check_figure_layout.py"), "--display-pt", "432", *map(str, NN_FIGURES)]),
    ]:
        code, output = nn_command(cmd)
        add("FAIL" if code else "PASS", f"NN {name}", output.strip().splitlines()[-1] if output.strip() else "no output")
    appendix_paths = sorted((ROOT / "paper/latex/nn").glob("appendix-a*.tex"))
    appendix_texts = [p.read_text() for p in appendix_paths]
    tags = []
    for text in appendix_texts:
        tags.extend(re.findall(r"\\a[A-Za-z]+fixedtag\{([^}]+)\}", text))
    ns_problems = nn_appendix_namespace_problems(appendix_texts)
    add("FAIL" if ns_problems else "PASS", "NN appendix namespaces",
        "; ".join(ns_problems) or f"{len(tags)} unique eq tags, 0 eq/theorem collisions")
    float_hits = []
    for tpath in list((ROOT / "paper/latex/nn/tables").glob("*.tex")) + [ROOT / "paper/latex/nn/appendix-c.tex"]:
        if re.search(r"\\begin\{table\*?\}", tpath.read_text()):
            float_hits.append(tpath.name)
    add("FAIL" if float_hits else "PASS", "NN supp non-float tables",
        f"floating tables: {float_hits}" if float_hits else "0 floating table envs in supp tables")
    fails = [row for row in local_results if row[0] == "FAIL"]
    for level, name, detail in local_results:
        print(f"  [{level:4s}] {name:36s} {detail}")
    print(f"\nSUMMARY: {len(local_results) - len(fails)} PASS / {len(fails)} FAIL")
    gate = "当前为候选版，未完成独立复核，不得视为合格/可提交/submission-ready"
    print("GATE: " + gate)
    actual = {label: sha(path) for label, path in NN_OBJECTS.items() if path.is_file()}
    if not no_write:
        lines = [f"# P1 Neural Networks v1.3 freeze check — {date.today().isoformat()}", "",
                 gate, "", "| Object | SHA256 |", "|---|---|"]
        lines.extend(f"| `{label}` | `{actual.get(label, 'MISSING')}` |" for label in NN_OBJECTS)
        lines.extend(["", "| Level | Item | Detail |", "|---|---|---|"])
        lines.extend(f"| {level} | {name} | {detail.replace('|', '/')} |" for level, name, detail in local_results)
        (NN_BUILD / "FREEZE.md").write_text("\n".join(lines) + "\n")
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--emit", action="store_true", help="print the object hash table only")
    ap.add_argument("--no-write", action="store_true", help="do not write FREEZE.md")
    ap.add_argument("--object-set", choices=("scis", "nn"), default="scis")
    ap.add_argument("--self-test", action="store_true", help="run detector controls before the NN checks")
    args = ap.parse_args()

    if args.object_set == "nn":
        if args.self_test and not nn_self_test():
            return 1
        if args.emit:
            for label, path in NN_OBJECTS.items():
                print(f"| `{label}` | `{sha(path) if path.is_file() else 'MISSING'}` |")
            return 0
        return check_nn(no_write=args.no_write)
    if args.self_test:
        ap.error("--self-test is defined for --object-set nn")

    actual = {p: sha(ROOT / p) for p in OBJECTS.values() if (ROOT / p).exists()}
    if args.emit:
        print(emit_table({p: actual.get(p, "MISSING") for p in OBJECTS.values()}))
        return 0

    print(f"=== freeze_check.py  {date.today().isoformat()}  root={ROOT} ===")
    head = run(["git", "rev-parse", "--short", "HEAD"]).strip()
    dirty = run(["git", "status", "--porcelain"]).strip().splitlines()
    print(f"git HEAD={head}  dirty={len(dirty)}  python={sys.executable}\n")

    check_freeze_table()
    check_manifest()
    check_copies()
    check_mechanical()
    check_audit()
    check_alarms()
    check_venue_items()
    check_font_consistency()
    actual_map = {p: sha(ROOT / p) for p in OBJECTS.values() if (ROOT / p).exists()}
    check_doc_hashes(actual_map)
    check_independent_review()

    fails = [r for r in results if r[0] == "FAIL"]
    warns = [r for r in results if r[0] == "WARN"]
    for level, name, detail in results:
        print(f"  [{level:4s}] {name:28s} {detail}")
    print(f"\nSUMMARY: {sum(1 for r in results if r[0]=='PASS')} PASS / "
          f"{len(fails)} FAIL / {len(warns)} WARN")

    ac = ROOT / AUTHOR_CONFIRMATION
    author_ok = False
    if ac.exists():
        act = ac.read_text()
        author_ok = (actual_map.get("results/p1-scis/main/main-scis.pdf") in act
                     and actual_map.get("results/p1-scis/supp/main-scis-supp.pdf") in act)
    if author_ok:
        gate = ("当前为候选版；§十一.6 独立全页复核与作者肉眼确认已完成"
                "（主稿 16 页、补充 38 页）；投稿包/§十二/Portal/公开快照/"
                "clean-room/声明仍未完成，不得视为 submission-ready。")
    else:
        gate = ("当前为候选版，未完成新会话只读全页独立视觉复核与作者肉眼确认，"
                "不得视为合格 / 可提交 / submission-ready。")
    print("GATE: " + gate)

    if not args.no_write:
        out = ROOT / "results/p1-scis/FREEZE.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# P1 SCIS freeze check — {date.today().isoformat()}",
            "",
            f"git HEAD: `{head}`, dirty files: {len(dirty)}, python: `{sys.executable}`",
            "", gate.replace("当前", "**当前").replace("不得", "**不得") + "**",
            "", "## Current object hashes", "", emit_table(actual_map), "",
            "## Checks", "", "| Level | Item | Detail |", "|---|---|---|",
        ]
        for level, name, detail in results:
            lines.append(f"| {level} | {name} | {detail.replace('|', '/')} |")
        lines += ["", f"SUMMARY: {len(fails)} FAIL / {len(warns)} WARN", "",
                  f"Alarm register: `{ALARM_REGISTER}`; template behavior: `{VENUE_BEHAVIOR}`.", ""]
        out.write_text("\n".join(lines) + "\n")
        print(f"wrote {out.relative_to(ROOT)}")

    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
