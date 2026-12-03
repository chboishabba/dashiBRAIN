# Actual anatomical spiking source — local staged runbook

This is an independent anatomical **simulated** spike comparator, not the original arithmetic-trained recurrent E8CNS, a biological recording, or an exact reproduction of the Shiu model. Reuse MaleCNS original anatomical CSR ingestion, existing coarse presynaptic transmitter signs, and the existing LILA timed geometry receiver. Source graph remains offline relative to compact learner. Johl Brown programme; existing source authors credited independently; Shiu et al. Nature 2024 doi:10.1038/s41586-024-07763-9 motivates parameter scales; this adaptation uses exponential synapse, held input, exact linear interval integration, discrete threshold sampling and reset. No claim of physiological validation.

All references are {path,sha256}, relative to owning manifest or absolute. No synthetic graph fallback. Native engine requires local ROCm gfx803; CPU graph preparation and independent CPU reference tests only. Do not change the local GPU stack or launch CI.

## Stage S0 — actual graph and population
Use existing local MaleCNS weights/transmitter files, with source release and aggregate CSR extent determined from the actual original source receipt (do not substitute trained graph extent). Graph manifest schema malecns.anatomical-spike-graph.v1: release, sign_policy="existing_coarse_transmitter_sign", weights, transmitters, min_weight, expected_nodes, expected_edges (nonzero structural CSR entries). Existing loader applies the coarse transmitter feature including default sign for unknowns. For calibrated physiological claims, audit unknown and receptor-sensitive signs separately. Source compile may be expensive; no internal resumable ingestion yet. Use existing prepared data where possible; do not claim the full one-time compilation satisfies 90s.

```sh
timeout --signal=TERM --kill-after=5s 85s python -m scripts.run_malecns_spike_source compile --manifest "$GRAPH_MANIFEST" --manifest-sha "$(sha256sum "$GRAPH_MANIFEST" | cut -d' ' -f1)" --output anatomical.pt
```

Population manifest schema malecns.spike-population.v1: graph (compiled CSR ref), annotations (actual source annotation table), columns (e.g. ["somaNeuromere"] only if present), max_groups. Use <= floor(2048/(1+number of taus)) for current temporal audit. Compiler publishes original ordered string IDs, torch long population assignment (-1 for unannotated), and receipt binding graph and metadata. No assumption that original trained model addresses coincide.

```sh
timeout --signal=TERM --kill-after=5s 85s python -m scripts.compile_malecns_spike_population --manifest "$POP_MANIFEST" --manifest-sha "$(sha256sum "$POP_MANIFEST" | cut -d' ' -f1)" --order neurons.json --population pop.pt --receipt pop.json
```

## Stage S1 — freeze the physical clock and source model
Model manifest schema malecns.spike-model.v1: graph, sensor_dim, synapse_mv, lif={dt,tau_m,tau_s,threshold,delay_ticks,refractory_ticks,chunk}, ports=[{neuron_id,feature,gain_mv}], parameter_provenance, port_provenance, port_revision, clock_revision. Neuron IDs must be actual anatomical source IDs. Ports are explicit engineered sensory currents until anatomical/physiological correspondence is independently established; never remap trained graph addresses by ordinal. Use actual local sensor order and frozen physical chart; do not inject absolute pose, future observation or solver labels.

Example modelling scales (not measured MaleCNS parameters): tau_m=.020 seconds, tau_s=.005 seconds, threshold=7 mV relative to rest/reset, synapse_mv=.275 mV per signed synapse. If the measured body tick is exactly 0.0001 s, delay_ticks=18 and refractory_ticks=22; otherwise declare discrete delay and refractory rounding and quantify the error. dt must equal actual word tick_seconds exactly. Reset at body tick 0, not wall clock. Each current observation is held during the next interval; spike at exact next boundary belongs to the next strict-past bin. The initial spike bin is empty. The continuous teacher's post-observation state and pre-boundary spike feature are therefore different causal phases; test lag and matched information rather than equate them. No spontaneous input in this initial comparator. Report silent/runaway activity, firing-rate distributions, signed/source perturbation controls and sensitivity; do not infer competence from a firing rate.

## Stage S2 — actual retained body episode replay
Run manifest schema malecns.timed-spike-run.v1: model, word (actual hashed physical episode bank), episode_id. Engine loads the source CSR into native GPU independently of LILA, gathers only active presynaptic outgoing incidences, keeps complete delayed ring/membrane/synapse/refractory state and absolute tick across shards. Full source is not a compact resident learner. One source child per <=90 s, cooperative deadline before serialization; supervisor hard timeout covers child. If graph/hash/load consumes the budget before any tick, report blocker and improve persistent source preparation; no hidden CPU fallback. New children reload graph, so charge startup costs. Native floating accumulation may alter near-threshold spikes; repeated same-input GPU and CPU reference parity needed.

```sh
python -m scripts.run_malecns_spike_campaign --manifest "$RUN_MANIFEST" --directory "$RUN_DIR" --timeout 90 --max-ticks 10000 --max-children 4
```

Reinvoke identical registration to continue. Completed chain receipt complete.json lists ordered absolute shard refs. A terminated child with a published shard but missing receipt is an orphan and must be inspected, not silently promoted. Current test covers carried state cloning, not actual hard-timeout serialization/restart hardware parity.

## Stage S3 — direct LILA consumer
In LeechTransformer PR #5, manifest schema x369.anatomical-spike-join.v1: run_manifest, shards (complete ordered chain refs), neuron_order, population, population_receipt, port_revision, clock_revision. Join verifies exact state-chain identity and strict event time/addresses; final-boundary events are excluded. At most 2M events per episode; if exceeded, implement bounded streaming population compression rather than drop spikes. cns_revision equals model manifest SHA, shared across distinct body episode manifests.

```sh
timeout --signal=TERM --kill-after=5s 85s python -m scripts.x369_join_anatomical_spike_shards --manifest "$JOIN_MANIFEST" --manifest-sha "$(sha256sum "$JOIN_MANIFEST" | cut -d' ' -f1)" --output timed-spikes.pt
```

Use existing x369_audit_timed_cns and x369_export_timed_geometry_keys, no changes to native learner except already integrated geometry target schema. Signal kind simulated_spikes. Register train/dev/heldout, frozen geometry and common lag cohort. Compare continuous source, simulated source, shuffled and no geometry. Spike model here replays retained local observations; does not yet control the body independently. Fit a spike-population motor readout and independently execute native closed-loop spiking teacher before claiming a sensorimotor teacher advantage. Actual recorded spikes remain separately attributed. Full reverse learned-source writeback not implemented by this comparator; prior compact CNS reverse recipient remains owner.

## Executed finite reference
Exact source blob affd41672f87077780938aa48afd53f7bed5542b, Torch 2.10.0 CPU, independent scipy matrix exponential and dense signed incidence/event-queue reference. 32 random graphs, 100 ticks each; 16,064 checks, 920 emitted events, max state discrepancy 7.105427357601002e-15. Active outgoing incidences 3,535 vs 147,000 all-edge visits (97.60% fewer logical edge visits in this particular sparse-firing fixture; not runtime, GPU throughput or actual CNS compression). 64 carried-state clone comparisons included. Committed regression test subset. Agda deterministic state/emission segmentation lemma source-written; no kernel run. No actual MaleCNS graph compilation, real simulator, anatomical port calibration, native ROCm, full suite or learned competence executed here.
