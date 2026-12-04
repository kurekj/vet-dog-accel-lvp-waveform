#!/bin/bash
# Final assembly of the R1 package (run locally in Git Bash from paper4/):
#   bash scripts/build_r1.sh [--allow-incomplete]
set -e
cd "$(dirname "$0")/.."
ALLOW=""
for a in "$@"; do [ "$a" = "--allow-incomplete" ] && ALLOW="--allow-incomplete"; done
SP="${SPLICE:-scripts/assemble_ms_r1.py}"
MS=ms_scirep_r1
cp r1/analysis_r1/figs/*.pdf $MS/figs/
cp r1/analysis_r1/table_main.tex r1/analysis_r1/table_caltiers.tex r1/analysis_r1/table_delta.tex r1/analysis_r1/table_interv_base.tex $MS/tables/
python scripts/make_numbers_r1.py r1/analysis_r1 $MS $ALLOW
python scripts/make_numbers_r1b.py r1/analysis_r1b r1/analysis_r1 $MS      # exploratory baseline-referenced analyses
python scripts/make_numbers_r1d.py r1/analysis_r1c r1/analysis_r1b $MS
python scripts/make_numbers_r1c.py r1/analysis_r1c r1/analysis_r1 $MS
cp "$SP" /dev/null; python "$SP"
cd $MS
for f in main response_R1 supplementary_R1; do
  pdflatex -interaction=nonstopmode $f.tex > /dev/null 2>&1 || true
  [ $f = main ] && { bibtex main > /dev/null 2>&1 || true; pdflatex -interaction=nonstopmode $f.tex > /dev/null 2>&1 || true; }
  pdflatex -interaction=nonstopmode $f.tex > /dev/null 2>&1 || true
  echo "$f: errors=$(grep -c '^! ' $f.log) undefined_refs=$(grep -c 'Warning.*undefined' $f.log) $(grep 'Output written' $f.log)"
done
cd ..
python scripts/flatten_scirep_local.py $MS flat_scirep_r1 ../overleaf_scirep_v5_R1.zip
