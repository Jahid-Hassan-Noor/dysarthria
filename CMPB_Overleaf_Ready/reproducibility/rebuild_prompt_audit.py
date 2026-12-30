"""Copy shareable TORGO prompt-match audit outputs from this repository.

Run after v10/v10.5/prompt_match.py has produced its saved outputs. The
third-party transcript text and raw corpus recordings are intentionally
excluded from the submission archive.
"""
from pathlib import Path
import csv
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[2]
DEST = Path(__file__).resolve().parent
SOURCE = ROOT / "v10/v10.5/outputs/prompt_match"
TARGET = DEST / "prompt_match"
TARGET.mkdir(exist_ok=True)

with (SOURCE / "matched_recordings.csv").open(newline="") as stream:
    selected = list(csv.DictReader(stream))
columns = ("source_id", "relative_path", "physical_speaker_id", "label",
           "mic_type", "prompt_sha256", "prompt_type", "raw_seconds",
           "preprocessed_seconds")
with (TARGET / "selection_ids.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    for row in selected:
        writer.writerow({**{name: row[name] for name in columns
                           if name != "prompt_sha256"},
                         "prompt_sha256": hashlib.sha256(
                             row["prompt_key"].encode("utf-8")).hexdigest()})

with (SOURCE / "speaker_scores.csv").open(newline="") as stream:
    scores = list(csv.DictReader(stream))
score_columns = ("arm", "seed", "outer_fold", "physical_speaker_id", "label",
                 "n_utterances", "probability", "threshold")
with (TARGET / "speaker_scores.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=score_columns)
    writer.writeheader()
    writer.writerows({name: row[name] for name in score_columns} for row in scores)

copied = ("coverage.json", "source_alignment_audit.json",
          "per_seed_metrics.csv", "paired_bootstrap.csv",
          "matching_coverage_by_speaker.csv", "speaker_duration_features.csv",
          "duration_distribution.csv", "original_prompt_mix_by_group.csv",
          "original_prompt_mix_by_speaker.csv")
for name in copied:
    shutil.copyfile(SOURCE / name, TARGET / name)

source_audit_path = TARGET / "source_alignment_audit.json"
source_audit = json.loads(source_audit_path.read_text())
source_audit["original_prompt_file_validation"] = (
    "not performed: the original TORGO prompts/ files are not in the local "
    "audio mirror or workspace")
source_audit["official_source_and_terms"] = (
    "https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html")
source_audit_path.write_text(json.dumps(source_audit, indent=2, sort_keys=True) + "\n")

manifest_path = DEST / "audit_manifest.json"
manifest = json.loads(manifest_path.read_text())
source_files = manifest["source_files"]
source_files["prompt_match/selection_ids.csv"] = (
    "derived from v10/v10.5/outputs/prompt_match/matched_recordings.csv; "
    "source IDs and SHA-256 prompt digests, no transcript text")
source_files["prompt_match/speaker_scores.csv"] = (
    "selected columns from v10/v10.5/outputs/prompt_match/speaker_scores.csv")
for name in copied:
    source_files[f"prompt_match/{name}"] = (
        f"v10/v10.5/outputs/prompt_match/{name}"
        + ("; annotated copy documenting unavailable original prompts/ files"
           if name == "source_alignment_audit.json" else ""))
manifest["counts"].update({
    "prompt_match_selection_rows": len(selected),
    "prompt_match_speaker_score_rows": len(scores),
    "prompt_match_distinct_prompts": len({row["prompt_key"] for row in selected}),
})
manifest["prompt_match_provenance"] = {
    "source_url": source_audit["source_url"],
    "source_sha256": source_audit["source_sha256"],
    "mapping_sha256": source_audit["mapping_sha256"],
    "original_prompt_file_validation": source_audit["original_prompt_file_validation"],
    "redistribution": "derived IDs and scores only; no corpus audio or prompt text",
}
manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

files = sorted(path for path in DEST.rglob("*") if path.is_file()
               and path.name != "SHA256SUMS")
with (DEST / "SHA256SUMS").open("w") as stream:
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        stream.write(f"{digest}  {path.relative_to(DEST)}\n")
print(f"Packaged {len(selected)} selections and {len(scores)} scores")
