"""Master registry. Historical evidence is deliberately separate from V11 validation."""
import pandas as pd
from v11.core import ROOT,HERE,OUT,write_csv,write_json,read_json,sha256
DESCRIPTIONS="""01|Nested speaker-disjoint TORGO evaluation
02|Locked TORGO-to-UA-Speech evaluation
03|Speaker-disjoint within-UA-Speech evaluation
04|Reverse UA-Speech-to-TORGO transfer
06|Random utterance versus speaker-disjoint split
07|Leave-one-speaker-out validation
08|Multi-seed stability
09|Duration-only classification
10|Recording-count-only classification
11|Silence-ratio-only classification
12|Energy and amplitude-only classification
13|Spectral-descriptor-only classification
14|Combined recording descriptors
15|Separately trained background-only and non-speech classifier
16|Permitted metadata-only classification
17|Paired detector-versus-shortcut comparison
18|Incremental predictive information beyond duration and recording descriptors
19|Silence-only inference with unchanged trained detectors
20|Duration-overlap evaluation
21|Pitch-preserving speaking-rate intervention
22|Vocoder round-trip processing control
23|Within-speaker duration-variance intervention
24|Fixed-length padding and silence manipulation
25|Background-noise swapping between diagnostic groups
26|Speech-preserving background removal
27|Channel and microphone response simulation
28|Factorial speech-rate silence total-duration intervention
29|Intervention dose-response and monotonicity analysis
30|Alternative time-stretching algorithm replication
31|Prompt matching
32|Microphone matching
33|Equal recording counts
34|Joint prompt microphone and count matching
35|Duration-distribution matching
36|Speech-active versus total recording duration
37|Word-only versus multiword prompts
38|Raw versus preprocessed duration
39|Sex-stratified and confound-balanced evaluation
40|Layer-wise duration prediction
41|Layer-wise dysarthria classification
42|Speaker identity prediction probes
43|Corpus and microphone identity probes
44|Representation displacement under interventions
45|Cross-model CKA representation similarity
46|Duration-information removal through representation projection
47|Post-removal probing and dysarthria evaluation
48|Duration-balanced training sampling
49|Randomized silence and duration augmentation
50|Background and channel augmentation
51|Duration-adversarial representation learning
52|Combined shortcut-aware training
53|Pre/post mitigation reliance comparison
54|Post-mitigation bidirectional cross-corpus evaluation
55|Preservation of clinically meaningful predictive information
56|Recording budgets of 1 5 10 20 and 50
57|Microphone robustness across M2-M8
58|Multiple-SNR noise robustness
59|Audio compression and resampling robustness
60|Preprocessing and silence-trimming sensitivity
61|Training-set size and speaker-count sensitivity
62|Decision-threshold sensitivity
63|Severity-stratified sensitivity and errors
64|Intelligibility-stratified performance
65|Mild dysarthria detection where verified labels permit
66|Speaker-level false-positive and false-negative analysis
67|Calibration and reliability diagrams
68|Selective prediction and uncertainty-based abstention
69|Clinical operating-point analysis
70|Cross-model prediction and failure agreement
71|Frozen versus full fine-tuning versus LoRA
72|Base versus Large encoder comparisons
73|Mean versus attention pooling
74|Last-layer versus multilayer aggregation
75|Paired physical-speaker bootstrap confidence intervals
76|Speaker-level permutation tests
77|Prespecified equivalence-margin analysis
78|Multiple-comparison correction
79|Statistical precision and sample-size limitations
80|Observed ranking headroom and incremental predictive value"""
HISTORY={
1:"v10/outputs/reference_training/v10_reference_speaker_oof_predictions.csv",2:"v10/outputs/external/M3_speaker_predictions.csv",6:"v7/outputs/v7_split_protocol_comparison.csv",8:"v10/outputs/reference_training/v10_reference_per_seed_metrics.csv",9:"v10/outputs/v10_2/duration_paired_per_seed_metrics.csv",14:"v10/outputs/confounds/confound_per_seed_metrics.csv",15:"v10/v10.4/outputs/background/summary.json",17:"v10/outputs/v10_2/duration_paired_speaker_bootstrap_ci.csv",18:"v10/v10.4/outputs/duration_increment/summary.json",19:"v10/outputs/confounds/confound_per_seed_metrics.csv",20:"v10/outputs/subsets/matched_duration_per_seed_metrics.csv",21:"v10/outputs/v10_3_rate/rate_intervention_summary.json",22:"v10/outputs/v10_3_rate/rate_intervention_summary.json",23:"v10/v10.4/outputs/spread/summary.json",25:"v10/v10.5/RESULTS.md",26:"v10/v10.5/RESULTS.md",31:"v10/v10.5/outputs/prompt_match/per_seed_metrics.csv",32:"v10/v10.5/outputs/prompt_match/per_seed_metrics.csv",33:"v10/v10.5/outputs/prompt_match/matching_coverage_by_speaker.csv",34:"v10/v10.5/outputs/prompt_match/paired_bootstrap.csv",35:"v10/outputs/subsets/matched_duration_per_seed_metrics.csv",37:"v10/v10.5/outputs/prompt_match/per_seed_metrics.csv",38:"v10/v10.5/outputs/prompt_match/per_seed_metrics.csv",41:"v9/v9_publication/figure_sources/fig14_per_layer_linear_probe.json",56:"v10/outputs/subsets/uaspeech_m3_budget_per_draw_metrics.csv",57:"v10/outputs/external/M8_per_seed_metrics.csv",60:"v9/README.md",62:"v10/v10.4/outputs/threshold/summary.json",64:"v10/outputs/diagnostics/uaspeech_m3_intelligibility_groups.csv",66:"v10/outputs/diagnostics/torgo_speaker_error_audit.csv",67:"v10/outputs/calibration/brier_ece_per_seed.csv",69:"v10/outputs/calibration/torgo_only_threshold_policies.csv",73:"v10/publication/tables/table04_controlled_ablations.md",74:"v10/publication/tables/table04_controlled_ablations.md",75:"v10/outputs/v10_2/primary_torgo_bootstrap_ci.csv",79:"REPRODUCIBILITY_AUDIT.md",80:"v10/v10.4/outputs/duration_increment/summary.json"}
MODELS=[("M01","Frozen WavLM Base","WAVLM_BASE"),("M02","Frozen WavLM Large","WAVLM_LARGE"),("M03","Frozen wav2vec 2.0 Base","WAV2VEC2_BASE"),("M04","Frozen wav2vec 2.0 Large","WAV2VEC2_LARGE"),("M05","Frozen HuBERT Base","HUBERT_BASE"),("M06","Frozen HuBERT Large","HUBERT_LARGE"),("M07","Frozen Whisper encoder","openai/whisper-base"),("M08","Fully fine-tuned WavLM Base","WAVLM_BASE"),("M09","LoRA fine-tuned WavLM Base","WAVLM_BASE"),("M10","openSMILE eGeMAPS","eGeMAPSv02"),("M11","openSMILE ComParE","ComParE_2016"),("M12","MFCC baseline","frozen V8 13 mean+SD"),("M13","Recording-duration baseline","raw four-statistic"),("M14","Recording-level descriptor baseline","raw and fixed V8 spectral descriptors")]
def validated_settings(model):
    ready=[]
    for setting in ["E01","E02","E03","E04"]:
        p=OUT/"metrics"/model/(setting+".json")
        if p.is_file():
            lock=read_json(p);pred=OUT/lock.get("predictions","")
            if lock.get("validated") and pred.is_file() and sha256(pred)==lock.get("prediction_sha256"):
                ready.append(setting)
    return ready
def finetune_settings(model):
    ready=[]
    for setting in ["E01","E02","E03","E04"]:
        p=OUT/"private"/"finetune"/model/(setting+".csv")
        if p.is_file() and (OUT/"metrics"/model/(setting+".csv")).is_file():
            d=pd.read_csv(p)
            if not d.duplicated(["seed","speaker"]).any() and d.seed.nunique()==5 and all(g.speaker.nunique()==(15 if setting in ["E01","E04"] else 28) for _,g in d.groupby("seed")):
                ready.append(setting)
    return ready
BASE={9:"M13",10:"E10",11:"E11",12:"E12",13:"E13_strict",14:"M14",16:"E16",36:"E36",38:"E38"}

# New scopes deliberately retain PARTIAL even if all local tests passed.  A
# pilot, a historical reanalysis, or a single available encoder is not the
# full supervisor-specified scientific experiment.
EXTENSIONS={}
def ext(ids, module, file, scope, audit):
    for n in ids: EXTENSIONS[n]=(module,file,scope,audit)
C="v11/evaluation/roadmap_cached.py"; CA="statistics/roadmap_cached/"
F="v11/evaluation/roadmap_followup.py"; FA="statistics/roadmap_followup/"
A="v11/interventions/roadmap_audio.py"; AA="statistics/roadmap_audio/acoustic/"
S="v11/interventions/roadmap_summary.py"
B="v11/evaluation/roadmap_baselines.py"; BA="statistics/roadmap_baselines/"
L="v11/probes/roadmap_layers.py"; LA="statistics/roadmap_layers/"
for ns,file,scope in [
    ([16],"metadata.csv","Fixed semantic metadata; source-only thresholds; 4 settings, 5 seeds"),
    ([20,31,32,33,34,35,37,39],"matching_metrics.csv","Label-blind transductive diagnostic matching, coverage recorded; TORGO prompt mapping not official; M01 + duration"),
    ([17,75],"paired_comparisons.csv","Paired same-physical-speaker bootstrap, 4 common models"),
    ([42,43],"representation_probes.csv","Last four WavLM layers; closed-set identity diagnostic; grouped corpus/mic probes"),
    ([48,74],"balanced_and_layers.csv","Equal weight across per-speaker duration bins; source-only fit; last vs last-four"),
    ([61],"training_size.csv","Five seeds, 4 settings, reduced source speaker counts, WavLM and duration"),
    ([76,78],"permutation_holm.csv","9999 target-speaker permutations + Holm across 8 exploratory transfer association tests; not paired model superiority or confirmatory"),
    ([79],"precision.csv","Exact binomial intervals per seed and class; repeated seeds are not independent"),
]:
    ext(ns,C,CA+file,scope,CA+"audit.json")
for ns,file,scope in [
    ([8],"seed_stability.csv","Five-seed ranges and spread for 4 common models"),
    ([36,38],"duration_definition_pairs.csv","Paired duration definition comparison on identical physical speakers"),
    ([57],"historic_channel_pairs.csv","Historical locked M2–M8 predictions paired to M3 on available speakers; not fresh channel extraction"),
    ([44],"wavlm_padding_displacement.csv","Fresh locked WavLM padding embeddings, 215 recordings, identity gate passed"),
    ([67],"calibration.csv","Source-inner-OOF Platt calibration; nonpositive slope rejected; 4 models"),
    ([68],"source_locked_abstention.csv","Abstention cutoff from source inner OOF distances only; exploratory"),
    ([73],"pooling_paired.csv","Matched mean vs learned recording attention, fixed ten-recording last-layer projected bags; not original head comparator"),
]:
    ext(ns,F,FA+file,scope,FA+"audit.json")
for ns,file,scope in [
    ([15,19,24,26,27,58,59,60],"interventions_metrics.csv","86 recordings, all 43 speakers, 5 seeds and 4 settings; acoustic pilot; unchanged clean head and separately trained quiet classifier; representative SSL runs pending"),
    ([21,22,30],"artifact_controls.csv","Independent WSOLA and phase-vocoder round trips; artifact controls exploratory, independent speech/pitch validation missing"),
    ([23],"duration_spread_summary.csv","Within-speaker duration equalization and sham; 2 recordings/speaker, no causal claim"),
    ([25],"background_swap_contrast.csv","Same/opposite diagnosis quiet-frame swap; incomplete donor coverage, active proxy samples exactly preserved"),
    ([28],"factorial_interactions.csv","Rate-by-added-silence interactions; total duration derived, no independent speech validation"),
    ([29],"dose_monotonicity.csv","Speaker dose monotonicity and previous locked-WavLM padding evidence"),
    ([49,50,51,52,53,54],"mitigation_vs_control.csv","Source-only matched bottleneck; 86-recording acoustic pilot, augmentation and gradient reversal; end-to-end SSL training pending"),
    ([55],"clinical_preservation_proxy.csv","Official UA intelligibility subgroup sensitivity proxy, not independent clinical validation"),
]:
    ext(ns,S if file in ["artifact_controls.csv","duration_spread_summary.csv","background_swap_contrast.csv","factorial_interactions.csv","dose_monotonicity.csv"] else A,AA+file,scope,AA+("summary_audit.json" if file in ["artifact_controls.csv","duration_spread_summary.csv","background_swap_contrast.csv","factorial_interactions.csv","dose_monotonicity.csv"] else "audit.json"))
for ns,file,scope in [
    ([6],"split_diagnostic.csv","Additional matched recording sample; intentionally overlapping split compared with grouped split; recording-level diagnostic only"),
    ([7],"additional_loso.csv","Additional eight descriptor baselines; physical speaker LOSO"),
    ([56],"additional_budgets.csv","M12–M14 fixed-source test-only 1/5/10/20/50; WavLM result separately available"),
    ([39],"sex_balanced.csv","Target-label-informed sex-by-diagnosis balanced diagnostic subset, not model selection"),
]:
    ext(ns,B,BA+file,scope,BA+"audit.json")
ext([40,41],L,LA+"M01_all_layers.csv","Fresh real-weight all-layer WavLM probes on 86 matched recordings; grouped speaker folds; other architectures pending",LA+"M01_audit.json")

def build():
    rows=[]
    for line in DESCRIPTIONS.splitlines():
        num,desc=line.split("|"); n=int(num); eid=f"E{n:02}"
        models="M01-M14" if n<=8 or 66<=n<=70 else "M01,M03,M05"
        settings="E01,E02,E03,E04"
        if n in BASE: models="M13" if n in [9,36,38] else "M14"
        if n in [71]: models="M01,M08,M09"
        if n==72: models="M01-M06"
        if n==57: settings="E02; E03 where channel available"
        if n in [63,64,65]: settings="E02,E03 (verified UA intelligibility only; severity independent)"
        status="PENDING"; validation="not executed"; code=""; output=""; deps="protocol and applicable model outputs"; reason=""
        hist=HISTORY.get(n,"")
        if hist and not (ROOT/hist).exists(): hist=""
        if hist: status="PARTIAL"; validation="historical evidence only; V11 coverage incomplete"
        if n in BASE:
            path=OUT/"metrics"/BASE[n]
            if all((path/f"E{i:02}.json").exists() and read_json(path/f"E{i:02}.json")["validated"] for i in range(1,5)):
                status="VALIDATED" if n not in [16,36,38] else "PARTIAL"
                validation="four settings; 5 seeds; source-only fitted scaler/threshold; speaker completeness"
                code="v11/run_baselines.py"; output=str(path.relative_to(ROOT)); deps="manifest and frozen partitions"
                if n==16: reason="sex-only metadata; other permitted variables pending"
                if n==36: reason="energy proxy, not verified active speech; paired comparison pending"
                if n==38: reason="both duration definitions executed; paired comparison pending"
        if 1<=n<=4 or n==8:
            status="PARTIAL"; validation="three baseline configurations and shortcut variants in all four settings; not all architectures"
            code="v11/run_baselines.py"; output="v11/outputs/metrics"
        if n==77: status="BLOCKED"; reason="Clinically justified prespecified equivalence margin needed"; validation="no equivalence test performed"
        if n==65: status="BLOCKED"; reason="No verified independent mild-dysarthria labels in manifest; intelligibility is not severity"
        if n in [6,7,17,18,40,41,46,47,67,68,70,74,80]:
            evidence={
                6:"statistics/utterance_split_diagnostic.csv",7:"statistics/loso.csv",
                17:"statistics/paired_auc.csv",18:"statistics/incremental_auc.csv",
                40:"statistics/duration_projection.csv",41:"metrics/E41_last4_layer4/E04.json",
                46:"statistics/duration_projection.csv",47:"statistics/duration_projection.csv",
                67:"publication/reliability_source.csv",68:"publication/risk_coverage_source.csv",
                74:"publication/fig06_last_four_layer_probe.csv",80:"statistics/incremental_auc.csv"
            }.get(n)
            if evidence and (OUT/evidence).exists():
                status="PARTIAL"; output="v11/outputs/"+evidence
                validation="Executed exploratory scoped comparison; full roadmap scope remains"
                code=("v11/evaluation/diagnostics.py" if n in [6,7] else "v11/baselines/increment.py" if n in [18,80] else "v11/probes/duration_projection.py" if n in [40,46,47] else "v11/features/frozen.py" if n in [41,74] else "v11/publication/report.py")
        if n in [71,72]:
            status="BLOCKED"; code="v11/training/finetune.py" if n==71 else "v11/encoders/frozen.py"; reason="CUDA / checkpoint availability, see audit"
            if n==71 and all(len(finetune_settings(m))==4 for m in ["M01_matched","M08","M09"]):
                status="PARTIAL"; reason="Matched predictions present; full independent validation pending"; validation="All four evaluation settings for the three matched configurations have complete repeated speaker predictions"; output="v11/outputs/private/finetune"
            if n==72 and all(len(validated_settings(m))==4 for m in ["M02","M03","M04","M05","M06"]):
                status="PARTIAL"; reason="Complete common-protocol predictions present; architecture-specific paired comparison pending"; validation="Base/Large encoders executed under common protocol"; output="v11/outputs/metrics"
        if n in [24,29] and (OUT/"statistics/padding_effects.csv").exists():
            status="PARTIAL"; code="v11/interventions/padding.py"; output="v11/outputs/statistics/padding_effects.csv"; validation="215 recordings; fresh identity gate passed; locked heads; exploratory subset and dose; fixed-total-length manipulation pending"
        if n in [33,56] and (OUT/"statistics/recording_budget.csv").exists():
            status="PARTIAL"; code="v11/evaluation/budgets.py"; output="v11/outputs/statistics/recording_budget.csv"; validation="Four settings, five seeds, common WavLM fixed-source budget evaluation; additional architectures pending"
        if n in [39,62,64,66,69,70]:
            file={39:"sex_stratified_errors.csv",62:"threshold_sensitivity.csv",64:"intelligibility_errors.csv",66:"failure_agreement.csv",69:"threshold_sensitivity.csv",70:"failure_agreement.csv"}[n]
            if (OUT/"statistics"/file).exists():
                status="PARTIAL"; code="v11/evaluation/clinical.py"; output="v11/outputs/statistics/"+file; validation="Descriptive source-locked predictions, no clinical threshold tuning"
        if n==79:
            status="PARTIAL"; output="v11/PROJECT_AUDIT.md"; validation="43-person limitation and paired intervals documented; formal precision analysis pending"
        if n==75 and (OUT/"statistics/paired_auc.csv").exists():
            status="PARTIAL"; output="v11/outputs/statistics/paired_auc.csv"; code="v11/publication/report.py"; validation="paired speaker bootstrap computed for completed benchmark comparisons"
        if n in EXTENSIONS:
            module,file,scope,audit=EXTENSIONS[n]
            if (OUT/file).is_file() and (OUT/audit).is_file() and read_json(OUT/audit).get("code_sha256",read_json(OUT/audit).get("code"))==sha256(ROOT/module):
                status="PARTIAL"; code=module; output="v11/outputs/"+file; validation=scope
                reason="Full roadmap validation across representative models/cohorts remains"
            elif status=="PENDING":
                code=module; reason="Stage implemented; run and audit evidence required"
        if n==45:
            code=L; candidates=list((OUT/LA).glob("*_cross_model_cka.csv"))
            if candidates:
                status="PARTIAL"; output=str(candidates[0].relative_to(ROOT)); validation="Recording-ID-aligned cross-encoder CKA on available checkpoints"
            else:
                status="BLOCKED"; output="v11/outputs/"+CA+"cka.csv"; validation="Within-WavLM layer CKA computed; cross-model CKA implementation ready"; reason="Second verified encoder checkpoint/extraction required"
        if n in [63,65,77]:
            code=F; reason="Verified independent severity labels required" if n in [63,65] else "Approved clinically justified prespecified equivalence margin required"
            status="BLOCKED"; validation="Gated implementation; prerequisites not supplied"
            evidence=OUT/FA/("verified_severity.csv" if n in [63,65] else "equivalence_interval_check.csv")
            if evidence.exists():
                status="PARTIAL"; output=str(evidence.relative_to(ROOT)); validation="Gated descriptive analysis; no prospective clinical validation"
        duration=""
        if n in BASE and (OUT/"metrics"/BASE[n]).exists():
            duration=round(sum(read_json(p).get("seconds",0) for p in (OUT/"metrics"/BASE[n]).glob("E*.json")),3)
        rows.append(dict(experiment_id=eid,description=desc,priority=1 if n<=4 else 2 if n<=18 else 3 if n<=39 else 4 if n<=55 else 5,applicable_models=models,evaluation_setting=settings,status=status,dependencies=deps,code_path=code,output_path=output,execution_duration_seconds=duration,validation_status=validation,failure_reason=reason,historical_evidence=hist))
    d=pd.DataFrame(rows); assert len(d)==79 and "E05" not in set(d.experiment_id)
    write_csv(HERE/"experiment_registry.csv",d)
    write_csv(HERE/"experiment_applicability.csv",d[["experiment_id","applicable_models","evaluation_setting","priority","dependencies"]])
    model_rows=[]
    for i,name,ckpt in MODELS:
        if i=="M01":
            ready=validated_settings("M01_mean_common"); status="PARTIAL"; note="Historical locked-head checks and common WavLM mean protocol; matched full model comparison pending"
        elif i in ["M08","M09"]:
            ready=finetune_settings(i);status="PARTIAL" if ready else "BLOCKED";note="Matched fine-tuning outputs available; end-to-end recovery and comparator audit required" if ready else "CUDA and storage unavailable; matched training implementation exists"
        else:
            ready=validated_settings(i);status="VALIDATED" if len(ready)==4 else "PARTIAL" if ready else "BLOCKED"
            note="Completed source-only common protocol settings; not full roadmap coverage" if ready else "Exact checkpoint or optional dependency required"
        model_rows.append(dict(id=i,name=name,checkpoint_identifier=ckpt,status=status,verified_common_settings=ready,n_verified_common_settings=len(ready),note=note))
    write_json(HERE/"model_registry.json",model_rows)
if __name__=="__main__": build()
