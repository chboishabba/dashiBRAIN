# P0 full MaleCNS executable teacher → E8 → LILA
Supersedes mechanism-only transfer priority. Cho/Kang/Kim arXiv:2610.10014
(Oct 7 2026), upstream https://github.com/joonghui0926/drosophila-connectome-cognitive-tasks
commit 68eb83160a5f5bd5c148d0fe8a58c36ef1425d7f.
Berg et al DOI 10.1016/j.cell.2026.08.015; preserve upstream MIT and
dataset attribution. Source exact annotated graph 166700 neurons,
25582938 directed edges, 124177617 contacts, 101 self edges, includes
isolates. Do not substitute earlier 164740-neuron region experiment.
Rows post, cols pre (our prior loader uses pre/post). Fixed interfaces,
trainable theta per edge with indegree normalization; counts are topology
metadata, not learned weights. Addition 3584/775/792 train/val/test;
reported 92.77 vs 67.93% rewire. Language fixed 100 words and paired
order reversal 61.59 vs 44.17%. Separate models; not fly memories.
Minnick et al arXiv:2610.33881 Oct24 navigation and associative reversal;
cyborg fly arXiv:2611.31644 Nov23 engineered-actuator controls;
Shiu et al Nature DOI 10.1038/s41586-024-07763-9 separate FlyWire
reference. Reproduce each named carrier separately, not a mixed graph.

## First source-written executable cut (addition)
Use upstream flystudy download/prepare and train-addition with published
config/seeds (README), selected checkpoint-best.pt, no fake weights.
Upstream CUDA training campaign is not yet reproduced on gfx803;
test sparse native edge backend first, bounded microbatch changes are
a distinct registration, not paper-equivalent. Do not trigger CI.
scripts/run_malecns_e8_teacher.py uses installed exact upstream
source blobs, exact graph hash and checkpoint dataset correspondence.
capture one indexed example per process with --graph DIR --dataset
FILE --checkpoint FILE --checkpoint-sha SHA --split train --index I
--output PACKET; --stride 8 by default. Original teacher logits/state
checked against independent upstream forward, signed recurrence actual.
Capture train/validation/test separately, output immutable. Each phase
externally timeout 90s; completed packets persist; long single capture
can time out (no mid-trajectory resume yet). No full-scale run executed.
Manifest is JSON list of {path,sha256} exact packet files.
fit --graph ... --dataset ... --checkpoint ... --checkpoint-sha ...
--manifest TRAIN.json --rank 8 --scale .05 --output CHART.pt.
Fit POD Q and nonlinear U only on training state/activation snapshots.
DEIM sampled rows S, M=Q^T U (U_S)^-1, C=(AQ)_S, B exact sampled
input and R=original readout Q. Actual trained signed source edge
weights in C. z'=(1-alpha)z+alpha M tanh(Cz+Bu). This is a truly
reduced recurrent executor, not full graph plus output compression.
E8 control nearest D8 union D8+half coset per eight coordinates,
quantize every recurrent step. Continuous POD/DEIM control required;
rank and scale chosen on validation, never test. Fit stores Q and
sites for reconstruction, compact inference uses M,C,B,R only.
Q is not itself an E8 lattice proof. E8 rounding stores float words,
no compressed bit rate or intrinsic E8 advantage asserted.
score --chart CHART.pt --chart-sha SHA --manifest VAL.json
--split validation --output SCORES.pt; identical frozen chart on test
after registration. Score task accuracy and teacher agreement, export
paired original and reduced final hidden keys with same causal expression.
This is first bounded addition cut, not full reproduction, language
adapter, graph-hierarchical adaptive reopening, or student transfer.
Need separate scalar quantization, random basis, matched topology,
rank 8/24/48 ladders and true byte/latency cost, source step residual
and port certification, stronger training split completeness checks.
No adaptive refinement claims: residual source state retained in capture,
fine reopen and recursive graph contraction remain next implementation.

## Transfer reverse-solve
Use Leech PR5 actual Plato centered rotation/scale, train-only
same causal expression/event anchor and disjoint groups, dev
functional layer selection. First compare uncompressed teacher key
vs continuous reduced vs E8 reduced key, recipient self-swap, random/
shuffled map, text-only and answer-distillation controls. Correct
anchor pairs require actual donor/recipient behavior on training;
never align by answer labels alone or expose answer in prefix.
Frozen interventions first, then persistent student key objective
and ordinary generation with donor absent. If recipient lacks
decoder/transition capability, train matched task port, separate
representation reuse from newly learned skill. Score unseen operand
pairs and heldout channel pairs/reversal; biological sensory
association task requires explicit sensory port, cannot equate
English label with experience. Learn action/transition geometry
with matched interventions, not only terminal logits. Transfer
the executable circuit knowledge, not claim recovered fly lifetime memory.


## Level 4 reciprocal transfer and invariant discovery — 2026-12-03
Canonical Level 4 / I0–I5 ledger: https://github.com/chboishabba/dashi_agda/blob/8bd0eeedcfec14f7e91f1739ad78b9baf4c10562/Docs/roadmaps/MaleCNSPaper9ResidentCompressionP020261203.md. Extend body levels 1–3 (descending, coordination, whole-body) with concurrent geometry comparison; preserve B0–B6 task ladder and W0–W7 native acceptance. E8CNS teaches LILA; LILA independently embodies and learns; transfer LILA knowledge back into cloned trainable compact CNS, independently test symbol arithmetic/language and preserved motor competence, then re-transfer. Simulated carriers only; no literal living fly speech or biological identity.
Reuse existing Stanford fit_plato_key, fit_charts, JEPA spectral_positive_chart, signed residual/operator factors and #1550 conditional carrier proofs. LILA scripts/x369_bidirectional_geometry.py 9d680f72/d26b8a56/5ed8e7e1: train-only same-event alignment both directions, common rank/negative controls, heldout local transition/consumer probes, bounded independent positive graph eigenspace comparator. scripts/x369_fly_geometry_capture.py 7b521e9f: actual offline paired causal state capture, two-way recipient motor-step intervention and self/shuffle controls, detached geometry objective. models/x369_cns_symbol_recipient.py c972999a/3c59b6d1: direct reverse causal symbol training into actual compact M/C parameters, frozen-core port-only comparator, retained frozen body ports and old command replay through same learned core; no live LILA at inference. Source topology untouched, old calibration historical; actual body/language/math capabilities require separately admitted data and matched donor-absent evaluation. Agda BidirectionalEmbodiedConsumerExact 53125a4b conditional common-carrier trace transport; actual commuting/section hypotheses and kernel unpaid.
Independent NumPy mathematical diagnostic: 32 fixtures widths 3/8/16/24, 160 positive checks, max error 4.53e-14, 64 shuffled/altered-dynamics negative controls. Not actual learned geometry or repository module execution. Source-written regression d49aad17/8c9d7fee unexecuted. Need pinned actual source and calibrated body, train/dev/heldout causal banks and matched whole-domain transfer, actual rank/compression and native resource costs, integrated body and reverse-symbol runner, persistent replay and forgetting/positive transfer, independent donor-absent physical/symbolic acceptance. Preserve same native LILA ordinary language P0, no unrelated expansion/no CI.


## Level 4 reciprocal learning campaign integration — 2026-12-03
Canonical revised ledger, artifact schemas and local command contract: https://github.com/chboishabba/dashi_agda/blob/989844be0ffd2185a006dd6301d715a890c4bd8a/Docs/roadmaps/MaleCNSPaper9ResidentCompressionP020261203.md. Retain common-carrier I0–I5, compact W0–W7 and embodied B0–B6; these source-written runner integrations do not pay actual source, native GPU, physical or learned transfer acceptance.

LILA #5: d3248dd6 extracts existing anchored compact admission independently of LILA backbone; 99b7f48e frozen-core expert-body port calibration; 651bfc98/b48a9c15 offline detached motor/state targets on actual retained local words, separate evaluator-only prior-body targets. 1e09134d/132ff188/2119cc48 native FlyStudent task/action/process/geometry/relational and matched-length shuffled controls, independent geometry weights, existing adaptive_step or AdamW, train-only fixed chart. 547f2258/c80cddf7 train-only native LILA causal symbol-boundary capture, explicit finite tokenizer-ID dictionary, answer mask and duplicate/conflicting/collapsed prompt rejection. 300d0f7e/ab1ba18d native reverse compact CNS symbol learning, frozen/trainable core, matched/shuffled/no keys, independent body-retention objective with frozen calibrated body bridges; self-contained literal/dictionary checkpoints and strict wave-buffer restore; donor-absent symbolic evaluation and independent prior-body command replay. No original source graph, LILA, source hot packet or calibration checkpoint required by reverse eval. Bounded known-length symbol exact match is not unconstrained language ability. Fixed-word command replay is not free physical rollout. f945c4ba reuses original P0 hard <=90s child, exclusive lock/receipts, parent and schedule verification, resumable immutable boundaries; reload cost still charged, actual hard timeout/restart unpaid. 6b714d63 source-written integration tests, not yet full suite executed.

Executed local exact-source helper verification: Git blob f246bd4f4716717827c927f10efa0ff54954e946, CPU Torch 2.10.0+cpu, 3013/3013 checks across 128 randomized symbol prefix/answer pairs, causal recorded token boundaries on a controlled probe, mask and invalid-bank refusals. Loader imports stubbed to refuse, not trained LILA or actual CNS/native GPU. No new formal kernel acceptance.

Next: actual pinned MaleCNS/compact calibration and physical expert/body factory; independent teacher competence, student closed-loop acquisition/rollout and intervention audit; verified symbolic/grounded arithmetic task banks and native key capture; reciprocal donor-absent training/heldout/retention and re-transfer, matched aggregation and native cost, hard restart verification. Source/compact maze P0 independent; no CI, no fabricated source or physical ability, no literal living-fly cognition claim.
