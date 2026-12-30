"""Align a pinned public TORGO transcript index to the frozen local WAV inventory.

The text index preserves original TORGO speaker/session/microphone/utterance
paths. This script resolves the Kaggle mirror's flattened names to those paths;
it never assumes matching utterance numbers across different speakers.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import re
import urllib.request
from pathlib import Path

import pandas as pd

from support import FROZEN, HERE, OUT, sha256, write_csv, write_json

REVISION = "c8727bcc236e546df3bc8551a67f71e1c1596408"
SOURCE_URL = ("https://huggingface.co/datasets/jindaznb/np-torgo/resolve/"
              f"{REVISION}/torgo%20%281%29.csv")
SOURCE_SHA256 = "b07df83c13ce4a3f114dbf1d469419b234716974df1f83d6e1f2c44a0ac5cc47"
ORIGINAL = re.compile(
    r".*/(?P<speaker>F\d+|FC\d+|M\d+|MC\d+)/Session(?P<session>[\d_]+)/"
    r"wav_(?P<microphone>arrayMic|headMic)/(?P<utterance>\d+)\.wav$")
FLATTENED = re.compile(
    r"wav_(?P<microphone>arrayMic|headMic)_(?P<speaker>F\d+|FC\d+|M\d+|MC\d+)"
    r"(?:S(?P<session>\d+))?_(?P<utterance>\d+)\.wav$")


def _keys(paths: pd.Series, pattern: re.Pattern, *, local: bool) -> pd.DataFrame:
    keys = paths.str.extract(pattern)
    if local:
        # The mirror leaves F01's single Session1 suffix off the folder name.
        keys["session"] = keys.session.fillna("01")
    else:
        # Original M01/Session2_3 is flattened to M01S02 in this WAV mirror.
        keys["session"] = keys.session.replace({"2_3": "2"})
    keys["session"] = keys.session.str.lstrip("0")
    keys["microphone"] = keys.microphone.map({"arrayMic": "array", "headMic": "head"})
    if local:
        # One mirror file has the extra suffix 0094.wavTMP.wav and is excluded.
        malformed = keys.isna().any(axis=1)
        if malformed.sum() != 1 or not paths[malformed].iloc[0].endswith("0094.wavTMP.wav"):
            raise ValueError("Unexpected flattened TORGO path")
    elif keys.isna().any(axis=None):
        raise ValueError("Unexpected original TORGO path")
    return keys


def build(source_bytes: bytes, metadata: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    actual_hash = hashlib.sha256(source_bytes).hexdigest()
    if actual_hash != SOURCE_SHA256:
        raise ValueError(f"Public prompt index changed: {actual_hash}")
    source = pd.read_csv(io.BytesIO(source_bytes), dtype=str)
    if set(source) != {"session", "audio", "text", "speaker_id", "test_data"}:
        raise ValueError("Public prompt index schema changed")
    source = source.rename(columns={"session": "source_recording_id"})
    source = source.join(_keys(source.audio, ORIGINAL, local=False))
    if (source.speaker_id != source.speaker).any():
        raise ValueError("Speaker code disagrees with original audio path")
    if source.text.isna().any() or source.text.str.strip().eq("").any():
        raise ValueError("Missing transcript in public prompt index")
    key = ["speaker", "session", "microphone", "utterance"]
    if source.duplicated(key).any():
        raise ValueError("Duplicate source utterance identity")
    # Simultaneous microphones must agree on the intended text for the same trial.
    if (source.groupby(["speaker", "session", "utterance"]).text.nunique() > 1).any():
        raise ValueError("The two TORGO microphones disagree on prompt text")
    local = metadata.join(_keys(metadata.relative_path, FLATTENED, local=True))
    if local.dropna(subset=key).duplicated(key).any():
        raise ValueError("Duplicate local utterance identity")
    if (local.speaker.dropna() != local.loc[local.speaker.notna(), "physical_speaker_id"]).any():
        raise ValueError("Local speaker code disagrees with frozen metadata")
    joined = local.merge(source[key + ["text"]], on=key, how="left", validate="one_to_one",
                         indicator=True)
    if len(joined) != len(metadata) or joined.source_id.duplicated().any():
        raise AssertionError("Prompt alignment changed local recording inventory")
    matched = joined[joined._merge == "both"]
    if len(matched) != len(source):
        raise ValueError("Some public index rows have no exact local WAV identity")
    if matched.physical_speaker_id.nunique() != 15:
        raise ValueError("Public annotations do not cover all 15 speakers")
    mapping = matched[["source_id", "text"]].rename(columns={"text": "transcript"})
    audit = {
        "source_url": SOURCE_URL, "source_sha256": actual_hash,
        "source_rows": len(source), "frozen_recordings": len(metadata),
        "matched_recordings": len(mapping), "unmatched_local_recordings": len(metadata) - len(mapping),
        "speakers": int(matched.physical_speaker_id.nunique()),
        "match_basis": "exact original speaker/session/microphone/utterance path identity",
        "mic_transcript_conflicts": 0,
        "annotation_counts_by_speaker": matched.groupby("physical_speaker_id").size().to_dict(),
    }
    return mapping, audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-csv", type=Path, help="Use an already downloaded pinned CSV")
    args = parser.parse_args()
    if args.source_csv:
        content = args.source_csv.read_bytes()
    else:
        with urllib.request.urlopen(SOURCE_URL, timeout=60) as response:
            content = response.read()
    metadata = pd.read_csv(FROZEN / "features/usable_metadata.csv")
    mapping, audit = build(content, metadata)
    map_path = HERE / "torgo_prompts.csv"
    write_csv(map_path, mapping)
    audit["mapping_sha256"] = sha256(map_path)
    write_json(OUT / "prompt_match/source_alignment_audit.json", audit)
    print(audit)


if __name__ == "__main__":
    main()
