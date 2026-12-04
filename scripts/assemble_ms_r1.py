"""Assemble ms_scirep_r1/main.tex from main.tex (intro + methods already edited) and the
result/discussion fragments.  Idempotent: keeps a pristine copy main_base.tex."""
import io, os, shutil
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ms_scirep_r1')
if not os.path.exists(f'{R}/main_base.tex'):
    shutil.copy(f'{R}/main.tex', f'{R}/main_base.tex')
t = io.open(f'{R}/main_base.tex', encoding='utf-8').read()
res = io.open(f'{R}/_frag_results.tex', encoding='utf-8').read()
dis = io.open(f'{R}/_frag_discussion.tex', encoding='utf-8').read()
ins = {k: io.open(f'{R}/_frag_{k}.tex', encoding='utf-8').read().strip() if os.path.exists(f'{R}/_frag_{k}.tex') else ''
       for k in ('amplitude', 'realtime', 'disc_anchor', 'disc_rt', 'exploratory')}
res = res.replace('%%AMPLITUDE%%', ins['amplitude']).replace('%%REALTIME%%', ins['realtime'])
assert res.count('%%EXPLORATORY%%') == 1
res = res.replace('%%EXPLORATORY%%', ins['exploratory'])
dis = dis.replace('%%DISC-ANCHOR%%', ins['disc_anchor']).replace('%%DISC-RT%%', ins['disc_rt'])


def rep(a, b, n=1):
    global t
    assert t.count(a) == n, (t.count(a), a[:80])
    t = t.replace(a, b)


# preamble
rep("\\input{numbers}\n\\input{numbers_fallback}\n", "\\input{numbers}\n\\input{numbers_r1}\n\\input{numbers_r1b}\n\\input{numbers_r1c}\n\\input{numbers_r1d}\n\\input{verdicts}\n\\input{numbers_fallback}\n\\newcommand{\\codeDOI}{10.5281/zenodo.XXXXXXX}\n")
# abstract
a = t.index("\\begin{abstract}"); b = t.index("\\end{abstract}")
t = t[:a] + r"""\begin{abstract}
Accelerometer-based estimates of left ventricular (LV) pressure are usually validated with per-recording calibration, which can hide whether the sensor tracks change. We provide a subject-held-out benchmark on public recordings of \nDogs{} anaesthetised dogs (\rvUncAllBeats{} beats, nine haemodynamic states), with leave-one-dog-out cross-validation, reference-only null predictors and released code. A U-Net reconstructed waveform shape and timing in test dogs (within-dog correlation \rvMtEnsDogR{}; \rdNewR{} without a duplicated recording), but not uncalibrated absolute pressure. With offset and gain re-estimated from LV pressure in every recording, beat-level concordance was \rvRecPostSysCcc{} (systolic pressure) and \rvRecPostDpCcc{} (dP/dt$_{max}$), yet carrying the reference forward without the accelerometer scored higher (\rvNullRecSysCcc{}, \rvNullRecDpCcc{}). With one baseline calibration, agreement (\rvBaseSysCcc{}, \rvBaseDpCcc{}) was no better than assuming no change; dobutamine raised measured dP/dt$_{max}$ by \rvDsDobDpT{}\% but the estimate by \rvDsDobDpP{}\%. Post hoc, baseline-referenced features raised systolic concordance to \rxFeatRSysCcc{} (exploratory, dobutamine-dependent). A forward-only pipeline with 0.3 s look-ahead had similar waveform error. A preliminary ischaemia probe reached AUROC \probeBothRecAuroc{}, but \rvIscMkAuroc{} within one series. The accelerometer encodes pressure-waveform morphology; reference-free trending remains undemonstrated, and calibrated agreement should be reported alongside reference-only null predictors.
""" + t[b:]
# questions paragraph of the Introduction
a = t.index("We therefore asked three questions."); b = t.index("\\section*{Results}")
t = t[:a] + r"""We therefore asked four questions. (1) How accurately can a deep network reconstruct the continuous LVP waveform, and beat-level indices derived from it (systolic LVP, minimum diastolic LVP, dP/dt$_{max}$, dP/dt$_{min}$), from the epicardial accelerometer of a dog never seen during training? (2) What does a calibration against an invasive reference contribute to the apparent agreement, and does the estimator follow changes from baseline when it is calibrated only once? (3) Which methodological ingredients matter---architecture, input axes, ECG fusion, window length, training-set size, causal versus non-causal processing---and how robust is the mapping to noise and to a different experimental series? (4) Do the learned representations carry information on the ongoing intervention, in particular acute ischaemia? We answer these questions with a family of temporal encoder--decoder networks---a convolutional U-Net, an attention-augmented variant, a recurrent and a linear baseline---evaluated under leave-one-dog-out cross-validation, with agreement quantified by Bland--Altman and concordance analysis with dog-level cluster bootstrap, reference-only null predictors, and a battery of ablations.


""" + t[b:]
# results + discussion
a = t.index("\\section*{Results}"); b = t.index("\\section*{Methods}")
t = t[:a] + res.rstrip() + "\n\n\n" + dis.rstrip() + "\n\n" + t[b:]
io.open(f'{R}/main.tex', 'w', encoding='utf-8', newline='\n').write(t)
print('assembled', len(t))
