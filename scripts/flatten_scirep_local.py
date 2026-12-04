# -*- coding: utf-8 -*-
"""Build the FLAT Scientific Reports package locally (Windows/MiKTeX + poppler).

Usage: python flatten_scirep_local.py <src_dir> <out_dir> <zip_path>
- single self-contained main.tex (every \\input inlined),
- figures as 300 dpi PNGs in the root, referenced without subfolders,
- class/style/bst files + refs.bib + main.bbl in the root.
"""
import glob, io, os, re, shutil, subprocess, sys, zipfile

SRC, OUT, ZIP = [os.path.abspath(p) for p in sys.argv[1:4]]
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)

t = io.open(f'{SRC}/main.tex', encoding='utf-8').read()
for _ in range(3):
    for m in re.findall(r'\\input\{([^}]+)\}', t):
        f = f'{SRC}/{m}' + ('' if m.endswith('.tex') else '.tex')
        body = io.open(f, encoding='utf-8').read().rstrip('\n')
        t = t.replace('\\input{%s}' % m, '%% ---- inlined %s ----\n%s' % (m, body))
assert '\\input{' not in t, 'residual \\input remains'

used = sorted(set(re.findall(r'\{figs/([A-Za-z0-9_]+)\.pdf\}', t)))
for base in used:
    subprocess.run(['pdftoppm', '-png', '-r', '300', '-singlefile', f'{SRC}/figs/{base}.pdf', f'{OUT}/{base}'], check=True)
t = re.sub(r'\{figs/([A-Za-z0-9_]+)\.pdf\}', r'{\1.png}', t)
assert 'figs/' not in t, 'residual figs/ path'
io.open(f'{OUT}/main.tex', 'w', encoding='utf-8', newline='\n').write(t)

support = ['wlscirep.cls', 'naturemag-doi.bst', 'jabbrv.sty', 'jabbrv-ltwa-all.ldf', 'jabbrv-ltwa-en.ldf', 'refs.bib']
for f in support:
    shutil.copy(f'{SRC}/{f}', OUT)

for cmd in [['pdflatex', '-interaction=nonstopmode', 'main.tex'], ['bibtex', 'main'],
            ['pdflatex', '-interaction=nonstopmode', 'main.tex'], ['pdflatex', '-interaction=nonstopmode', 'main.tex']]:
    subprocess.run(cmd, cwd=OUT, capture_output=True, timeout=600)
log = io.open(f'{OUT}/main.log', encoding='utf-8', errors='replace').read()
print('errors:', [l for l in log.splitlines() if l.startswith('!')][:5])
print('undefined:', sorted(set(re.findall(r"(?:Reference|Citation) `([^']+)' on page", log)))[:10])
print([l for l in log.splitlines() if 'Output written' in l])

keep = ['main.tex', 'main.bbl'] + support + [f'{b}.png' for b in used]
if os.path.exists(ZIP):
    os.remove(ZIP)
with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in keep:
        z.write(f'{OUT}/{f}', f)
print('zip files:', len(keep), '->', ZIP)
