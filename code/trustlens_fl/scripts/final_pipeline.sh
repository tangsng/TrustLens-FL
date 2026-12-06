#!/bin/bash
# final_pipeline.sh -- regenerate every derived artefact from the complete experiment logs.
#   1) pull the V100 results (H100 results must already be in results/h100)
#   2) push the merged results (h100 + v100) to the V100 node
#   3) on the node: aggregate -> figures -> tables -> numbers.tex -> claim check
#   4) pull the artefacts back, then compile the paper locally and run the deliverable checks
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"            # JSS_FL_Paper
PAPER="$ROOT/paper"
M="/c/Users/ts/AppData/Local/Programs/MiKTeX/miktex/bin/x64"
cd "$HERE"

echo "== 1) pull V100"; bash sync_results.sh pull v100 2>&1 | grep -v "Permanently added" | tail -1
echo "== 2) push merged results to the V100"
( cd "$ROOT" && tar -czf /tmp/trustlens_merged.tar.gz results )
cd ~/.workbuddy/skills/gpu-server-runner
bash scripts/gpu-scp-up.sh /tmp/trustlens_merged.tar.gz "uploads/trustlens_merged.tar.gz" 2>&1 | tail -1
for f in analyze_results.py make_figures.py make_tables.py check_claims.py; do
  sed -i 's/\r$//' "$HERE/$f"; bash scripts/gpu-scp-up.sh "$HERE/$f" "projects/trustlens_fl/scripts/$f" 2>&1 | tail -1
done
echo "== 3) regenerate on the V100"
bash scripts/gpu-ssh.sh "rm -rf ~/runs/trustlens_merged && mkdir -p ~/runs/trustlens_merged && cd ~/runs/trustlens_merged && tar -xzf ~/uploads/trustlens_merged.tar.gz && cd ~/projects/trustlens_fl && TRUSTLENS_RESULTS=\$HOME/runs/trustlens_merged/results python3 scripts/analyze_results.py 2>&1 | tail -2 && python3 scripts/make_figures.py 2>&1 | tail -1 && python3 scripts/make_tables.py 2>&1 | tail -1 && echo '--- claim check:' && python3 scripts/check_claims.py 2>&1 | grep -E 'FAIL|claims hold'" 2>&1 | grep -v "Permanently added"
echo "== 4a) pull artefacts"
cd "$HERE" && bash sync_results.sh artifacts v100 2>&1 | grep -v "Permanently added" | tail -1
echo "== 4b) compile locally"
cd "$PAPER" && rm -f main.{aux,bbl,blg,log,out}
"$M/pdflatex.exe" -interaction=nonstopmode -halt-on-error main.tex > /dev/null 2>&1; echo "  pdflatex pass1 rc=$?"
"$M/bibtex.exe" main > /dev/null 2>&1
"$M/pdflatex.exe" -interaction=nonstopmode -halt-on-error main.tex > /dev/null 2>&1
"$M/pdflatex.exe" -interaction=nonstopmode -halt-on-error main.tex > compile.log 2>&1; echo "  pdflatex final rc=$?"
grep -E "Output written|^!" compile.log | head -3
echo "  undefined: $(grep -ciE 'Reference .* undefined|Citation .* undefined' compile.log)  overfull>20pt: $(grep -cE 'Overfull .hbox \([2-9][0-9]\.|Overfull .hbox \([0-9]{3,}' compile.log)"
for f in highlights cover_letter vitae; do "$M/pdflatex.exe" -interaction=nonstopmode -halt-on-error $f.tex > $f.compile.log 2>&1; echo "  $f rc=$? $(grep -E 'Output written' $f.compile.log | sed 's/Output written on //')"; done
echo "== 5) deliverable checks"
cd "$HERE" && python check_paper.py 2>&1 | grep -E "FAIL|ALL CHECKS|SOME CHECKS|claims hold"
