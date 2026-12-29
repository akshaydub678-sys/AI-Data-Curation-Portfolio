"""Reproducible Foundation-Model Data Curation & QA Pipelines.

Author: Akshay Dubey (github.com/akshaydub678-sys)
Run locally or in Colab: python run_all_pipelines.py
"""

import csv
import hashlib
import io
import json
import os
import re
import unicodedata

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from datasketch import MinHash, MinHashLSH
from datasets import Audio, load_dataset
from sklearn.metrics import cohen_kappa_score

os.makedirs("outputs", exist_ok=True)
print("Environment ready. Outputs will be saved to ./outputs/")


def main() -> None:
    # Pipeline 1: Pre-Training Web Text Curation, Deduplication & Contamination Check
    N_WEB = 5000
    MIN_CHAR_LEN = 200
    LSH_THRESHOLD = 0.8
    NUM_PERM = 64

    # Load GSM8K test prompts to build a 13-gram benchmark contamination index
    gsm_test = load_dataset("openai/gsm8k", "main", split="test")
    benchmark_13grams = set()
    for row in gsm_test:
        tokens = re.findall(r"\w+", (row.get("question") or "").lower())
        for i in range(max(0, len(tokens) - 12)):
            benchmark_13grams.add(" ".join(tokens[i : i + 13]))

    web_ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )

    seen_sha = set()
    lsh = MinHashLSH(threshold=LSH_THRESHOLD, num_perm=NUM_PERM)
    exact_dups = 0
    near_dups = 0
    short_rejects = 0
    contaminated_docs = 0
    retained_web = []

    for idx, row in enumerate(web_ds.take(N_WEB)):
        raw_text = row.get("text") or ""
        text = unicodedata.normalize("NFKC", raw_text)
        text = re.sub(r"\s+", " ", text).strip()

        if len(text) < MIN_CHAR_LEN:
            short_rejects += 1
            continue

        doc_hash = hashlib.sha256(text.lower().encode("utf-8")).hexdigest()
        if doc_hash in seen_sha:
            exact_dups += 1
            continue
        seen_sha.add(doc_hash)

        # 13-gram benchmark contamination check
        doc_tokens = re.findall(r"\w+", text.lower())
        is_contaminated = any(
            " ".join(doc_tokens[i : i + 13]) in benchmark_13grams
            for i in range(max(0, len(doc_tokens) - 12))
        )
        if is_contaminated:
            contaminated_docs += 1
            continue

        # Near-duplicate detection via 5-gram shingling + MinHash LSH
        words = text.lower().split()[:250]
        shingles = {" ".join(words[i : i + 5]) for i in range(max(1, len(words) - 4))}
        mh = MinHash(num_perm=NUM_PERM)
        for shingle in shingles:
            mh.update(shingle.encode("utf-8"))

        if lsh.query(mh):
            near_dups += 1
            continue

        lsh.insert(f"doc_{idx}", mh)
        retained_web.append(
            {
                "id": str(row.get("id", idx)),
                "url": row.get("url", ""),
                "sha256": doc_hash,
                "char_len": len(text),
                "text": text,
            }
        )

    with open("outputs/curated_web.jsonl", "w", encoding="utf-8") as f:
        for record in retained_web:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    if retained_web:
        pq.write_table(pa.Table.from_pylist(retained_web), "outputs/curated_web.parquet")

    web_metrics = {
        "dataset": "HuggingFaceFW/fineweb-edu (sample-10BT)",
        "records_processed": N_WEB,
        "short_text_rejects": short_rejects,
        "exact_duplicates": exact_dups,
        "near_duplicates": near_dups,
        "benchmark_contaminated": contaminated_docs,
        "duplicate_removal_pct": round(((exact_dups + near_dups) / N_WEB) * 100, 2),
        "retained_records": len(retained_web),
        "retention_pct": round((len(retained_web) / N_WEB) * 100, 2),
    }
    print("Pipeline 1 complete:", json.dumps(web_metrics, indent=2))

    # Pipeline 2: Post-Training Reasoning Trace & Preference Annotation QA
    gsm_train = load_dataset("openai/gsm8k", "main", split="train")
    gsm_valid = 0
    gsm_numeric_final = 0

    for row in gsm_train:
        question = (row.get("question") or "").strip()
        answer = (row.get("answer") or "").strip()
        if question and "####" in answer and len(answer.splitlines()) >= 2:
            gsm_valid += 1
            final_ans = answer.split("####")[-1].strip().replace(",", "")
            if re.fullmatch(r"-?\d+(\.\d+)?", final_ans):
                gsm_numeric_final += 1

    N_PREF = 2000
    uf_ds = load_dataset(
        "HuggingFaceH4/ultrafeedback_binarized",
        split="train_prefs",
        streaming=True,
    )

    rubric_a = []
    rubric_b = []
    flagged_rows = []

    for idx, row in enumerate(uf_ds.take(N_PREF)):
        score_chosen = float(row.get("score_chosen") or 0.0)
        score_rejected = float(row.get("score_rejected") or 0.0)
        margin = round(score_chosen - score_rejected, 3)

        # Dual QA rubrics simulating independent annotator acceptance thresholds
        a_pass = 1 if (score_chosen >= 7.0 and margin >= 1.0) else 0
        b_pass = 1 if (score_chosen >= 6.5 and margin >= 1.5) else 0
        rubric_a.append(a_pass)
        rubric_b.append(b_pass)

        if margin <= 0.5 or score_chosen < 6.0 or a_pass != b_pass:
            flagged_rows.append(
                {
                    "row_idx": idx,
                    "score_chosen": score_chosen,
                    "score_rejected": score_rejected,
                    "margin": margin,
                    "rubric_a_pass": a_pass,
                    "rubric_b_pass": b_pass,
                    "disagreement": int(a_pass != b_pass),
                }
            )

    kappa = round(float(cohen_kappa_score(rubric_a, rubric_b)), 3)
    low_margin_count = sum(1 for r in flagged_rows if r["margin"] <= 0.5 or r["score_chosen"] < 6.0)
    disagreement_count = sum(1 for r in flagged_rows if r["disagreement"] == 1)

    with open("outputs/post_training_qa_flags.csv", "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "row_idx",
            "score_chosen",
            "score_rejected",
            "margin",
            "rubric_a_pass",
            "rubric_b_pass",
            "disagreement",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flagged_rows)

    post_training_metrics = {
        "gsm8k_traces_audited": len(gsm_train),
        "gsm8k_valid_structure_pct": round((gsm_valid / len(gsm_train)) * 100, 2),
        "gsm8k_numeric_answer_pct": round((gsm_numeric_final / len(gsm_train)) * 100, 2),
        "ultrafeedback_pairs_audited": N_PREF,
        "low_margin_or_low_score_pairs": low_margin_count,
        "low_margin_rate_pct": round((low_margin_count / N_PREF) * 100, 2),
        "rubric_disagreements": disagreement_count,
        "dual_rubric_cohen_kappa": kappa,
    }
    print("Pipeline 2 complete:", json.dumps(post_training_metrics, indent=2))

    # Pipeline 3: Multimodal Speech / Audio Dataset Curation QA (OpenSLR LibriSpeech)
    N_AUDIO = 1000
    asr_ds = load_dataset(
        "openslr/librispeech_asr",
        "clean",
        split="validation",
        streaming=True,
    )
    asr_ds = asr_ds.cast_column("audio", Audio(decode=False))

    total_sec = 0.0
    valid_sec = 0.0
    valid_clips = 0
    rejected_clips = 0
    decode_errors = 0
    audio_manifest = []

    for idx, row in enumerate(asr_ds.take(N_AUDIO)):
        audio_info = row.get("audio") or {}
        audio_bytes = audio_info.get("bytes")
        transcript = (row.get("text") or "").strip()

        try:
            if audio_bytes is not None:
                samples, sample_rate = sf.read(io.BytesIO(audio_bytes))
            else:
                samples, sample_rate = sf.read(audio_info["path"])
        except Exception:
            decode_errors += 1
            rejected_clips += 1
            continue

        if getattr(samples, "ndim", 1) > 1:
            samples = samples.mean(axis=1)

        duration = len(samples) / float(sample_rate) if sample_rate else 0.0
        rms = float(np.sqrt(np.mean(np.square(samples)))) if len(samples) > 0 else 0.0
        word_count = len(transcript.split())
        total_sec += duration

        reasons = []
        if sample_rate != 16000:
            reasons.append("non_16khz")
        if not (1.0 <= duration <= 20.0):
            reasons.append("duration_out_of_bounds")
        if rms < 0.005:
            reasons.append("near_silence")
        if word_count < 2:
            reasons.append("short_transcript")

        is_valid = len(reasons) == 0
        if is_valid:
            valid_clips += 1
            valid_sec += duration
        else:
            rejected_clips += 1

        audio_manifest.append(
            {
                "clip_id": str(row.get("id", idx)),
                "sample_rate": sample_rate,
                "duration_sec": round(duration, 3),
                "rms_energy": round(rms, 5),
                "word_count": word_count,
                "status": "valid" if is_valid else "rejected",
                "rejection_reasons": ";".join(reasons),
            }
        )

    with open("outputs/audio_qa_manifest.csv", "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "clip_id",
            "sample_rate",
            "duration_sec",
            "rms_energy",
            "word_count",
            "status",
            "rejection_reasons",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(audio_manifest)

    audio_metrics = {
        "dataset": "openslr/librispeech_asr (clean validation)",
        "clips_audited": N_AUDIO,
        "clips_validated": valid_clips,
        "clips_rejected": rejected_clips,
        "decode_errors": decode_errors,
        "total_audio_hours": round(total_sec / 3600.0, 2),
        "validated_audio_hours": round(valid_sec / 3600.0, 2),
        "rejection_rate_pct": round((rejected_clips / N_AUDIO) * 100, 2),
    }
    print("Pipeline 3 complete:", json.dumps(audio_metrics, indent=2))

    # Export consolidated QA report and README metrics table
    summary = {
        "web_curation": web_metrics,
        "post_training_qa": post_training_metrics,
        "audio_curation": audio_metrics,
    }

    with open("outputs/qa_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    readme_table = f"""| Pipeline | Public Dataset | Records Audited | Key QA Outcome |
    | :--- | :--- | :---: | :--- |
    | Pre-Training Web Curation | FineWeb-Edu (sample-10BT) | {web_metrics['records_processed']:,} | {web_metrics['retention_pct']}% retained; {web_metrics['duplicate_removal_pct']}% exact/near dups removed; {web_metrics['benchmark_contaminated']} contaminated |
    | Post-Training Reasoning QA | OpenAI GSM8K (train) | {post_training_metrics['gsm8k_traces_audited']:,} | {post_training_metrics['gsm8k_valid_structure_pct']}% valid CoT structure; {post_training_metrics['gsm8k_numeric_answer_pct']}% numeric final answers |
    | Preference Annotation QA | UltraFeedback Binarized | {post_training_metrics['ultrafeedback_pairs_audited']:,} | {post_training_metrics['low_margin_rate_pct']}% low-margin/low-score flagged; Cohen's kappa = {post_training_metrics['dual_rubric_cohen_kappa']} |
    | Multimodal Audio QA | OpenSLR LibriSpeech (clean) | {audio_metrics['clips_audited']:,} | {audio_metrics['validated_audio_hours']} / {audio_metrics['total_audio_hours']} hrs validated ({audio_metrics['rejection_rate_pct']}% rejected) |
    """

    with open("outputs/README_RESULTS_TABLE.md", "w", encoding="utf-8") as f:
        f.write(readme_table)

    print("=== COPY THIS JSON BACK TO GEMINI FOR RESUME QUANTIFICATION ===")
    print(json.dumps(summary, indent=2))
    print("\n=== COPY THIS TABLE INTO YOUR GITHUB README.md ===")
    print(readme_table)


if __name__ == "__main__":
    main()
