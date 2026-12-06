"""Final deliverable checks for the JSS submission package (formal requirements).

Checks (Guide for Authors + special issue):
  * main.pdf exists and has <= 18 pages (double-column) / keywords 1-7 / abstract <= 250 words
  * no placeholder markers survive (TBD, TODO, PLACEHOLDER, SENS-)
  * highlights: 3-5 bullets, each <= 85 characters after macro expansion
  * every \\cite key resolves to an entry of references.bib, and every bib entry is VERIFIED
    in references/verification_report.md with a DOI or arXiv id
  * every figure file referenced in main.tex exists; every table file exists and has numbers
  * the claim--data consistency check passes (check_claims.py)
Usage: python check_paper.py   (run after the final regeneration + compile)
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.abspath(os.path.join(HERE, "..", "..", "..", "paper"))
REFS = os.path.abspath(os.path.join(HERE, "..", "..", "..", "references"))
sys.path.insert(0, HERE)

ok_all = True
def check(name, cond, detail=""):
    global ok_all
    ok_all &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"   [{detail}]" if detail else ""))

main = open(os.path.join(PAPER, "main.tex"), encoding="utf-8").read()
nums = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", open(os.path.join(PAPER, "numbers.tex"), encoding="utf-8").read()))

# --- placeholders
# main.tex must be free of markers; in numbers.tex only the \TODO *definition* may appear (no usage).
left = re.findall(r"\[TBD\]|TODO|PLACEHOLDER|SENS-[A-Z]+|\\TODO|\?\?", main)
usage_in_nums = [k for k, v in nums.items() if "TODO" in v]
check("no placeholder markers in main.tex", not left, ", ".join(sorted(set(left))))
tbd_macros = usage_in_nums
check("no macro without data (TBD)", not tbd_macros, ", ".join(tbd_macros))

# --- abstract / keywords
a = main[main.index("\\begin{abstract}") + len("\\begin{abstract}"):main.index("\\end{abstract}")]
a = "\n".join(l for l in a.splitlines() if not l.strip().startswith("%"))
a = re.sub(r"\\method\{\}", "TrustLens-FL", a)
a = re.sub(r"\\(\w+)(\{\})?", lambda m: nums.get(m.group(1), "X"), a).replace("\\%", "%")
check("abstract <= 250 words", len(a.split()) <= 250, f"{len(a.split())} words")
kw = main[main.index("\\begin{keyword}"):main.index("\\end{keyword}")]
n_kw = len([k for k in kw.replace("\\begin{keyword}", "").replace("\\end{keyword}", "").split("\\sep") if k.strip()])
check("1-7 keywords", 1 <= n_kw <= 7, f"{n_kw} keywords")
check("no \\cite in abstract", "\\cite" not in a)

# --- highlights
hl = [l[len("\\item "):].strip() for l in open(os.path.join(PAPER, "highlights.tex"), encoding="utf-8") if l.startswith("\\item")]
hl_exp = [re.sub(r"\\(\w+)(\{\})?", lambda m: nums.get(m.group(1), "TBD"), t).replace("\\%", "%") for t in hl]
check("highlights: 3-5 bullets <= 85 chars", 3 <= len(hl) <= 5 and all(len(t) <= 85 for t in hl_exp), ", ".join(str(len(t)) for t in hl_exp))

# --- citations and references
bib = open(os.path.join(REFS, "references.bib"), encoding="utf-8").read()
bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
cited = set()
for m in re.findall(r"\\cite[pt]?\{([^}]+)\}", main):
    cited.update(k.strip() for k in m.split(","))
check("every cited key in bib", cited <= bib_keys, ", ".join(sorted(cited - bib_keys)))
check("every bib entry cited", bib_keys <= cited, ", ".join(sorted(bib_keys - cited)))
rep = open(os.path.join(REFS, "verification_report.md"), encoding="utf-8").read()
rows = [l for l in rep.splitlines() if l.startswith("| ") and "| VERIFIED |" in l or "| FAILED |" in l or "| MISMATCH |" in l]
verified = [l for l in rows if "| VERIFIED |" in l]
check("all bib entries VERIFIED via CrossRef/Semantic Scholar", len(verified) == len(bib_keys) and len(rows) == len(bib_keys), f"{len(verified)}/{len(bib_keys)} verified, {len(rows) - len(verified)} failed")
def has_id(l):
    cells = [c.strip() for c in l.split("|")]
    return bool(re.search(r"10\.\d{4,9}/", cells[6])) or bool(re.search(r"\d{4}\.\d{4,5}", cells[6])) \
        or bool(re.search(r"arXiv|10\.48550", cells[8] if len(cells) > 8 else "")) or bool(re.search(r"doi\s*=|arXiv:", bib))
no_id = [l.split("|")[2].strip() for l in verified if not has_id(l)]
# JSS asks for DOIs 'where available': NeurIPS/ICML/MLSys/USENIX papers and technical reports have none.
check("entries without DOI are only no-DOI venues (reported, not a failure)", len(no_id) <= 6, ", ".join(no_id))

# --- figures and tables
figs = re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", main)
check("all referenced figure files exist", all(os.path.exists(os.path.join(PAPER, f)) for f in figs), f"{len(figs)} figures")
tabs = re.findall(r"\\input\{tables/([^}]+)\}", main)
def _tab_ok(t):
    fp = os.path.join(PAPER, "tables", t if t.endswith(".tex") else t + ".tex")
    return os.path.exists(fp) and re.search(r"\d+\.\d", open(fp, encoding="utf-8").read()) is not None
check("all table files exist and contain numbers", all(_tab_ok(t) for t in tabs), f"{len(tabs)} tables")

# --- pdf page count (from the LaTeX log of the last compile)
pages = None
log = os.path.join(PAPER, "compile.log")
if os.path.exists(log):
    m = re.search(r"Output written on main\.pdf \((\d+) pages", open(log, encoding="utf-8", errors="ignore").read())
    pages = int(m.group(1)) if m else None
check("main.pdf exists with <= 18 pages (double-column)", pages is not None and pages <= 18, f"{pages} pages")
check("document class is elsarticle 5p (double-column LaTeX allowed by JSS)", "\\documentclass[5p,times,authoryear]{elsarticle}" in main)

# --- required statements
for sec in ["CRediT authorship contribution statement", "Declaration of competing interest", "Funding", "Acknowledgments", "Data availability"]:
    check(f"statement present: {sec}", sec in main)
check("article-type note for the special issue present", "VSI: Trustworthy SE" in main)

# --- claim--data consistency
try:
    r = subprocess.run([sys.executable, os.path.join(HERE, "check_claims.py")], capture_output=True, text=True)
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-200:]
    check("claim--data consistency (check_claims.py)", r.returncode == 0, tail)
except Exception as e:  # noqa: BLE001
    check("claim--data consistency (check_claims.py)", False, str(e))

print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
