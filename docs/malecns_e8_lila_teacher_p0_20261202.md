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


## Level 4 P0 — clock-bound CNS/learner correspondence and physical B0 (2026-12-03)
Canonical revised ledger and exact local run/manifest contract: https://github.com/chboishabba/dashi_agda/blob/9527fef6796109ee0b8f94612c9ba823bc38de02/Docs/roadmaps/MaleCNSPaper9ResidentCompressionP020261203.md. Existing MaleCNS/E8CNS leaky tanh activity is continuous, not spikes; separate continuous_model/simulated_spikes/recorded_spikes, explicit neuron order and synchronized clock evidence. No pseudo-spikes or biological identity claim. Reuse temporal motor latent, Stanford/JEPA teacher geometry and Paper 9 streaming.
LILA #5 e2351478/eea77c41 sparse event count/multiscale exponential traces, strictly pre-boundary, matched lag cohort, train-only nuisance regression and residual common charts, observation/command/prior learner baseline and shifted control, future consequence conditional on command. 0e2bb41e/cee00805/4c2dc66a actual physics-clocked learner memory and final hidden key from same forward. a69f3ce8/ac1430a3 FlyGym 2.1 flat-ground B0 factory (headless CPU physics; local cue and body-segment distance proxy, not measured biological sensors), bab0fae9/1a2a5ff1 independent calibrated teacher and donor-free student physical rollout interfaces. B0 cue directly determines scripted command; fixed gait smoke only, constant credit for collection not true RL. 80ba1a10 continuous teacher replay on timed word, 84360665 attributed external spike CSV importer, fa787643/2945676a/b7597adc pinned same-boundary join, dev configuration before heldout. Actual LIF producer and recording sync unpaid. 526f9381/37722a70 finite compositional route bank (inverse/displacement/count), length 1–3 train, 4 dev, 5 heldout; explicit actual tokenizer IDs required. Source-written tests 6c172f76.
Executed exact alignment blob fa886a88622017476de648f8dea64642f1a2e0e8 CPU 10848 checks over 96 fixtures, max 3.55e-14; synthetic lag recovery same cohort baseline .72140, true lag .00731, shuffled .72851, zero lag .72267 (standardized learner MSE); reconstructed chart helper, not full repository run. Corrected task-bank blob 0f437c6294fa43f6eec3e86bfef7a39ba42e1c5a: all 4092 independent symbolic answer checks, 252/768/3072 train/dev/heldout; initial syntax defect corrected, actual tokenizer not run. No actual source/spike/model/physics or GPU acceptance. 
Next: user local regression and B0 physical smoke using canonical commands; actual source calibration, teacher and student physical acceptance, actual spike producer and timing/atlas receipt; B1/B2 obstacles/maze and real local sensor modalities with nontrivial policy/exploration reward; native symbol capture and paired physical-symbolic semantics, reverse transfer/retention/re-transfer, native cost/independent heldout. Full source writeback and kernel open, no CI.


## Timed CNS / physical transfer P0 synchronization — 2026-12-03

Canonical ledger: https://github.com/chboishabba/dashi_agda/blob/7f97251d02ce5e695b691c3a0834527abe412a1e/Docs/roadmaps/MaleCNSPaper9ResidentCompressionP020261203.md . Local runbook: https://github.com/chboishabba/LeechTransformer/blob/336b0c3b51e0e56d06f01e9bb13e16644a3cc78a/docs/X369_TIMED_CNS_PHYSICAL_TRANSFER_RUNBOOK_20261203.md .

Existing continuous MaleCNS tanh activation is not a spike recording. Timed CNS alignment e2351478/eea77c41, independent event import 84360665, continuous teacher capture 80ba1a10, native hidden+memory capture cee00805/4c2dc66a, exact train/dev binding 91970388, detached causal geometry target export 28c8914f and existing native learner integration 6da4d3df. Separate action teacher and geometry provenance; zero-lag training, common-cohort lag diagnostic, actual spike producer and sync unpaid. Physical FlyGym 2.1.0 plant a69f3ce8/126989da, teacher/student B0 rollouts bab0fae9/1a2a5ff1; grid wall/local-range geometry e9743849, physical maze shared runner f1b18215/044ebc15/8a8f8635, compiled wall pair refusal and native contact tick measurement 2a735727. B0 explicit cue is trivial control; reactive expert not guaranteed solver. Physical bank assembler d391ae85/2c7f4d72; warm student rounds b3400e91/5ea3a25f with ancestral split checks, optimizer reset and new train chart. Exact inverse/displacement/count symbol bank 526f9381 with route-length holdout. No true biological sensory or spike claim; original source graph stays cold. Executed CPU exact-blob fixture checks 9700 spike, 8194 physical local geometry; planted lag1 conditional association diagnostic .00731271 vs .72140282 nuisance and .728512 shuffled; actual trained network, physics, spike producer, native GPU, full suite, kernel, warm restart and heldout learning not executed. Run actual local B0/maze plant admission and pinned source calibration first, then matched independent rollouts, real activity alignment, warm learning and reverse symbolic/retention/retransfer. No CI or unrelated architecture expansion.


## Actual anatomical timed spiking source — 2026-12-03
Canonical producer ledger: https://github.com/chboishabba/dashi_agda/blob/c849cc6650cbfad398f0b8458f844d5733fb31fd/Docs/roadmaps/MaleCNSPaper9ResidentCompressionP020261203.md . Local source runbook: https://github.com/chboishabba/dashiBRAIN/blob/7e0eff0ee61a17cf7774e6f32bac10806454479a/docs/malecns_actual_spike_source_p0_20261203.md . Preserve learned continuous E8CNS and compact W0–W7 / B0–B6 / I0–I5. Separate anatomical simulated events from continuous trained activations and actual recordings. dashiBRAIN 1fe4df52 event-driven signed exponential LIF adaptation, b1b20a2c/4ed4adb2 actual anatomical graph and clock-bound sensory input runner, 542bd58a bounded immutable child supervisor, bac169dc exact source-order annotation population chart. LILA 3420b7e4/c2445b58 completed native event chain to existing timed audit/geometry learning schema, same graph/port/clock/population identity. Agda c2d903ac conditional deterministic emission segmentation reuses existing trajectory law, kernel unpaid. Executed exact CPU blob affd4167: 16064 finite checks, max state error 7.11e-15, 920 emitted events, 3535 vs 147000 logical edge visits in synthetic sparse fixture only. No actual graph, physical or GPU run. Native source offline, no CPU fallback, coarse transmitter signs and engineered sensory ports not physiological equivalence, not exact Shiu reproduction. Actual source calibration, physical admission, native threshold/restart/resource checks, independent spiking motor readout and closed-loop teacher, matched LILA transfer/retention/retransfer and full source writeback remain open. No CI, no fabricated spike or learned competence claim.


## Multiscale memory / Levin field / abstract geometry weld — 2026-12-03

Canonical cross-scale ledger: https://github.com/chboishabba/dashi_agda/blob/9ea74d7117def0ab250f5fe987b4434bceb973b0/Docs/roadmaps/MultiscaleMemoryFieldAbstractCNSP020261203.md. Master/PR re-audit recovers actual existing stable future quotient compiler, consumer-family repair, SI developmental state and membrane/power/chemistry, atomic residual/ProteinDNA3D, exact field-wave and body-modulated topology, full learning state residual, oriented-zero realization and distinct entropy-density roles. No second general memory ontology. Extend quantum→atomic→molecular→DNA/regulatory→cell→tissue→field→neural→cognitive→abstract/math/AI with typed source/intervention/consumer contracts, not literal identity or nonphysical field promotion. Keep native actual physical fly control and reciprocal learning as immediate P0.

Agda MultiscaleMemoryFutureConsumerExact f0c72b86/0e3a2372/b1c10a00 reuses stable future partition and consumer-family collision; exact balanced-current/shunt collision and actual imported developmental, field-phase, learning and oriented-zero witnesses. Kernel unpaid. Existing biological finite checker ee9e5be2 generalized, b9caee14 multiscale audit checks stable classes, shortest separating interventions and H(X)=H(O)+H(Q|O)+H(X|Q) for declared finite sampling masses. Local CPU audit exact blob 8bae240f + copied donor subset: 10 specimens, 112 states, 372 transition checks, 86 separating class pairs; not measured biological memory or thermodynamic entropy.

dashiBRAIN 8f1bcf27 native shared active incidence action; cedf747f/a26922c0 conductance shadow + independent fine replay. Retain g signed current and q total normalized conductance; zero current need not mean zero shunt. Real-arithmetic coarse and substep fine error bounds, strict threshold margins, same-event conditional, ambiguous step preserves prior state. Runner f1e9b52c/7a4694fa and supervisor e3599d06 persist q/error, stop on refusal; current/shadow/reference distinct pinned model identities; LILA 121e16dc join refuses incomplete/refused chains and carries physical-model label. Tests 9c22d983/aa0dcac9. Exact CPU source comparison: shadow 207264 checks, 3678 admitted/162 refused, zero admitted event mismatch; fine 53184 checks, 948 admitted/12 refused, zero admitted mismatch, distinct fixture cohorts. No outward numerical certificate or native performance claim. Use optional model conductance_shadow={reversals:[positive,negative],guard_mv} OR conductance_reference={reversals,guard_mv,substeps:1..256}; independent reset/fine checkpoint only, no invented fine state from coarse margin. Existing spike campaign, <=90s children. New source-specific gaps and admissibility/entropy boundaries documented in canonical ledger. Actual graph/physical plant/ports, native numerical and resource gates, spiking motor readout/free control, matched LILA transfer/retention, actual field and molecular kinetics, full source writeback, integrated regressions and Agda kernel remain unpaid. No CI or synthetic promotion.


## TOE source-forward and independent spiking motor P0 — 2026-12-03
Canonical cross-scale owner: https://github.com/chboishabba/dashi_agda/blob/47de724bc987218c00baac758cb4fca8a3a723c7/Docs/roadmaps/MultiscaleMemoryFieldAbstractCNSP020261203.md. #1217 zero-aware 3/6/9, #1291 guarded chart/seam and H15, #1281 consumer-relative reduction, #1550 original C2/C3 support/orientation, pants and path-cut sources reused; no physical identification by matching dimensions. Agda eb154a98 specializes actual existing ConsumerRelativeReductionKernelExact for fixed-intervention symmetry vs transported input square. Static observation invariance insufficient; separate fixed action, transported port and independent target realization. Phase-sector witness reuses existing field recruitment. Kernel unpaid. dashiBRAIN b68b077f/dcb60641 shares registered_engine with live policy. LILA 18e6100c/3a62be2a/7ac0b5fb/4316b16b strict-past live/offline population motor chart with train-only fit, dev direct-observation, constant and shifted-spike controls; 441cab62 adds independent --policy spike to physical maze. 64fc127f/a203cf32 detached spike teacher action and geometry labels on retained student word, separate source/checkpoint identity, existing native fly-transfer owner. CPU copied definitions vs direct sums 20480 scalar checks, max error 2.49e-14, 1280 exact address-transport boundaries. Committed e597dbd2 full offline/live and fixed-port tests unexecuted here. Actual source, plant, calibration, free teacher control, native training, physical competence and full integrated regressions remain unpaid. No CI, no biological or TOE promotion. Actual exact group reduction requires source-specific invariant subspace/ports/signed and conductance sums and threshold/reset closure, not annotation equality.


## Weighted synchronous source reduction — 2026-12-03
Canonical ledger: https://github.com/chboishabba/dashi_agda/blob/0ce744a18a26d2ac5d32b978c6c37bfea8cc32dc/Docs/roadmaps/MultiscaleMemoryFieldAbstractCNSP020261203.md. Exact incoming-equitable separate W+ and W− source squares (pre→post CSR, transpose for column states), identical sensory port words, shared local dynamics and synchronous initialization; original population multiplicities retained. Agda SpikeSynchronousPartitionExact b3426347/8e02b4ae uses existing trajectory transport, pointwise lift/restrict and exact grouped incidence lemma; kernel unpaid. dashiBRAIN d6a8e889/bd3fd696 exact sparse dyadic refinement and pinned compiler; guarded budget/iteration refusal, no approximate merge. LILA 0fce9f67/3b2527be weighted strict-past readout, 58c00da4 independent spike_equitable physical arm, 3900899d separate native replay/compare; tests 84736c78/0171b2e0. CPU exact compiler 513061 finite checks, zero observed state discrepancy, 832→237 nodes, 4271→1221 incidences, 4109 admitted steps and 48 matched refusals on constructed graphs; weighted readout copied definitions 15360 checks max discrepancy 5.68e-12. No actual anatomical compression, native speed, physiology, full regression or kernel result. Actual source/plant/calibration, native replay and free control remain P0. Exact quotient may be trivial; do not promote approximate clustering. One-time CPU compile not resumable, source bytes cold hash still charged, reduced FP64 vs original possible FP32 means native parity independent. 
