"""Verify the shareable lock files and recalculate headline speaker AUCs."""

from pathlib import Path
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict


ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def auc(records):
    patient = [float(row["probability"]) for row in records if row["label"] == "1"]
    control = [float(row["probability"]) for row in records if row["label"] == "0"]
    return sum(
        (p > c) + 0.5 * (p == c) for p in patient for c in control
    ) / (len(patient) * len(control))


for entry in (ROOT / "SHA256SUMS").read_text().splitlines():
    expected, relative_path = entry.split("  ", 1)
    actual = hashlib.sha256((ROOT / relative_path).read_bytes()).hexdigest()
    assert actual == expected, relative_path

lock = json.loads((ROOT / "deployment/v8_torgo_model_lock.json").read_text())
outer = rows("torgo_outer_speaker_predictions.csv")
inner = rows("torgo_inner_fold_predictions.csv")
transfer = rows("uaspeech_m3_speaker_predictions.csv")

for model in lock["models"]:
    seed = model["seed"]
    for filename, digest_name in (
        ("checkpoint", "checkpoint_sha256"),
        ("acoustic_scaler", "acoustic_scaler_sha256"),
    ):
        digest = hashlib.sha256((ROOT / model[filename]).read_bytes()).hexdigest()
        assert digest == model[digest_name], (seed, filename)
    seed_transfer = [row for row in transfer if int(row["seed"]) == seed]
    assert len(seed_transfer) == 28
    assert len({row["physical_speaker_id"] for row in seed_transfer}) == 28
    for row in seed_transfer:
        assert row["checkpoint_sha256"] == model["checkpoint_sha256"]
        assert float(row["threshold"]) == model["threshold"]

tor_auc = []
ua_auc = []
for seed in range(42, 47):
    tor_seed = [row for row in outer if int(row["seed"]) == seed]
    ua_seed = [row for row in transfer if int(row["seed"]) == seed]
    assert len(tor_seed) == 15
    tor_auc.append(auc(tor_seed))
    ua_auc.append(auc(ua_seed))
    for fold in range(5):
        held_out = {
            row["physical_speaker_id"] for row in tor_seed
            if int(row["outer_fold"]) == fold
        }
        training = {
            row["physical_speaker_id"] for row in inner
            if int(row["seed"]) == seed and int(row["outer_fold"]) == fold
        }
        assert len(held_out) == 3 and len(training) == 12
        assert held_out.isdisjoint(training)

assert round(sum(tor_auc) / 5, 3) == 0.850
assert round(sum(ua_auc) / 5, 3) == 0.966

# The prompt-match material is derived from a third-party text index. These
# checks verify selection balance and the saved numerical results; they do not
# independently validate transcript text against original TORGO prompts/.
manifest = json.loads((ROOT / "audit_manifest.json").read_text())
selection = rows("prompt_match/selection_ids.csv")
scores = rows("prompt_match/speaker_scores.csv")
per_seed = rows("prompt_match/per_seed_metrics.csv")
paired = rows("prompt_match/paired_bootstrap.csv")
coverage = json.loads((ROOT / "prompt_match/coverage.json").read_text())
source_audit = json.loads((ROOT / "prompt_match/source_alignment_audit.json").read_text())
provenance = manifest["prompt_match_provenance"]
assert provenance["source_url"] == source_audit["source_url"]
assert provenance["source_sha256"] == source_audit["source_sha256"]
assert provenance["mapping_sha256"] == source_audit["mapping_sha256"]
assert source_audit["matched_recordings"] == 16394
assert source_audit["frozen_recordings"] == 17630
assert coverage["status"] == "complete"
assert coverage["matched_microphone"] == "array"
assert coverage["shared_prompts"] == 87
assert len(selection) == manifest["counts"]["prompt_match_selection_rows"] == 1305
assert len(scores) == manifest["counts"]["prompt_match_speaker_score_rows"]
assert all(row["mic_type"] == "array" for row in selection)
assert len({row["source_id"] for row in selection}) == len(selection)
speaker_counts = Counter(row["physical_speaker_id"] for row in selection)
prompt_counts = Counter(row["prompt_sha256"] for row in selection)
assert len(speaker_counts) == 15 and set(speaker_counts.values()) == {87}
assert len(prompt_counts) == 87 and set(prompt_counts.values()) == {15}
assert Counter(row["prompt_type"] for row in selection) == {
    "word": 74 * 15, "multiword": 13 * 15}
assert all(len(row["prompt_sha256"]) == 64 for row in selection)

by_arm_seed = defaultdict(list)
for row in scores:
    by_arm_seed[(row["arm"], int(row["seed"]))].append(row)
for row in per_seed:
    key = (row["arm"], int(row["seed"]))
    subset = by_arm_seed[key]
    assert len(subset) == 15 and len({r["physical_speaker_id"] for r in subset}) == 15
    assert math.isclose(auc(subset), float(row["roc_auc"]), abs_tol=1e-12), key

means = defaultdict(list)
for row in per_seed:
    means[row["arm"]].append(float(row["roc_auc"]))
assert round(sum(means["duration_original"]) / 5, 3) == 0.964
assert round(sum(means["duration_raw"]) / 5, 3) == 0.825
assert round(sum(means["wavlm_matched"]) / 5, 3) == 0.750
for row in paired:
    assert int(row["draws"]) == 2000 and row["unit"] == "physical_speaker"
    assert float(row["lower_95"]) <= float(row["upper_95"])
    if row["metric"] == "roc_auc":
        point = (sum(means[row["first"]]) - sum(means[row["second"]])) / 5
        assert math.isclose(point, float(row["delta_first_minus_second"]),
                            abs_tol=1e-12)
print("Checksums, model lock, predictions and fold separation verified.")
print(f"TORGO pooled cross-validation mean AUC: {sum(tor_auc) / 5:.3f}")
print(f"UA-Speech M3 fixed-model transfer mean AUC: {sum(ua_auc) / 5:.3f}")
print("Prompt-match IDs, per-speaker AUCs and paired-bootstrap points verified.")
