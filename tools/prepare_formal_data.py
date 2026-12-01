#!/usr/bin/env python3
"""Fetch one pinned text file and freeze a deterministic coverage subset.

Standard library only. Default is a plan; writes/network require --execute.
No model loading, embedding execution, videos, or training occurs here.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import unicodedata
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
VOCAB = {
    "human": "person people woman women man men boy girl child children dancer athlete worker chef musician face portrait couple crowd baby soldier farmer runner",
    "animal": "dog dogs cat cats bird birds horse horses lion tiger elephant fox wolf deer bear rabbit fish dolphin whale butterfly butterflies eagle duck puppy kitten panda penguin insect turtle dragonfly",
    "flora": "flower flowers plant plants tree trees forest garden blossom blossoms blooming petals leaf leaves mushroom mushrooms meadow jungle rainforest fern ferns bamboo tulip sunflower rose orchid",
    "landscape": "mountain mountains river ocean lake desert snow clouds waterfall beach landscape sunrise sunset sky sea waves glacier volcano island canyon weather storm lightning coastline valley fog rain",
    "architecture": "architecture building buildings city street streets room kitchen castle house bridge temple corridor interior bedroom cathedral skyscraper apartment village palace library courtyard station alley church mansion office",
    "transport": "car cars truck bus train airplane aircraft plane motorcycle bicycle ship boat yacht sailboat vehicle vehicles helicopter spaceship rocket submarine tractor scooter tram taxi ferry racing",
    "object_food": "ball toy robot table glass book watch bottle coffee bread fruit furniture product dish dishes cake pizza food meal burger sculpture cup ceramic vase jewelry smartphone clock sandwich pasta sushi apple banana",
    "fantasy_other": "dragon wizard mythical alien surreal abstract animation geometric fairy magical fantasy monster enchanted hologram portal fractal cartoon animated cyberpunk demon ethereal astronaut galaxy",
}
VOCAB = {key: set(value.split()) for key, value in VOCAB.items()}
MOTION = set("walk walks walking run runs running jump jumping fly flying swim swimming dance dancing move moving spin spinning rotate rotating flow flowing drift drifting wave waving drive driving roll rolling climb climbing chase chasing fall falling float floating grow growing blow blowing ride riding gallop galloping pour pouring slide sliding".split())
CAMERA = set("camera pan pans panning zoom zooms zooming dolly tracking closeup aerial drone tilt tilts tilting handheld cinematic orbit orbits orbiting timelapse".split())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def tokens(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold(), flags=re.UNICODE)


def normalize(text):
    return " ".join(tokens(text))


def classify(words):
    # Main subjects tend to appear early. A noun in the opening 30 tokens
    # outweighs background nouns; this remains a lexical heuristic.
    scores = {key: sum((3 if i < 30 else 1) for i, word in enumerate(words) if word in terms)
              for key, terms in VOCAB.items()}
    positive = [key for key, value in scores.items() if value]
    subject = max(scores, key=scores.get) if positive else "fantasy_other"
    length = "short" if len(words) < 80 else "medium" if len(words) < 140 else "long"
    return subject, (length, bool(set(words) & MOTION), bool(set(words) & CAMERA)), positive


def shingles(words, width=3):
    return {" ".join(words[i:i + width]) for i in range(max(1, len(words) - width + 1))}


class NearIndex:
    """Exact lexical Jaccard against admitted rows, using an inverted index."""
    def __init__(self, threshold=0.8):
        self.threshold, self.lengths, self.postings = threshold, [], defaultdict(list)

    def duplicate(self, features):
        counts = Counter(index for feature in features for index in self.postings.get(feature, ()))
        return any(count / (len(features) + self.lengths[index] - count) >= self.threshold
                   for index, count in counts.items())

    def add(self, features):
        index = len(self.lengths)
        self.lengths.append(len(features))
        for feature in features:
            self.postings[feature].append(index)


def child(value):
    path = (ROOT / value).resolve()
    if ROOT not in path.parents:
        raise RuntimeError("All data writes must stay inside PROJECT_ROOT")
    return path


def file_entry(path, **extra):
    return {"path": str(path.relative_to(ROOT)), "size": path.stat().st_size, "sha256": sha(path), **extra}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def finish_source_metadata(source, output):
    """A valid data file alone is insufficient after a failed license fetch."""
    license_path = output.parent / "upstream-README.md"
    receipt_path = output.parent / "source-receipt.json"
    if license_path.exists() and receipt_path.exists():
        cached = json.loads(receipt_path.read_text())
        if (cached.get("status") != "passed" or cached.get("source") != source
                or cached.get("file", {}).get("sha256") != sha(output)
                or cached.get("readme", {}).get("sha256") != sha(license_path)
                or b"license: cc-by-nc-sa-4.0" not in license_path.read_bytes().lower()):
            raise RuntimeError("Existing source/license receipt differs; preserve and investigate")
        return
    with urllib.request.urlopen(source["readme_url"], timeout=60) as response:
        readme = response.read(1024 * 1024)
    if b"license: cc-by-nc-sa-4.0" not in readme.lower():
        raise RuntimeError("Pinned source README does not confirm its declared license")
    if license_path.exists() and license_path.read_bytes() != readme:
        raise RuntimeError("Existing pinned README differs; preserve and investigate")
    license_path.write_bytes(readme)
    write_json(receipt_path, {"status": "passed", "source": source, "file": file_entry(output),
                             "readme": file_entry(license_path),
                             "finished_utc": datetime.now(timezone.utc).isoformat()})


def fetch(spec):
    source = spec["source"]
    output = child(source["local_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if output.stat().st_size == source["size_bytes"] and sha(output) == source["sha256"]:
            finish_source_metadata(source, output)
            print("[reuse] Pinned source size and SHA256 verified")
            return
        raise RuntimeError("Existing source differs; preserve it and investigate")
    partial = output.with_suffix(output.suffix + ".partial")
    if partial.exists():
        raise RuntimeError("Partial download already exists; investigate instead of overwriting")
    try:
        request = urllib.request.Request(source["url"], headers={"User-Agent": "UltraFastWan-data-prep/1"})
        with urllib.request.urlopen(request, timeout=60) as response, partial.open("xb") as stream:
            size = 0
            while block := response.read(4 * 1024 * 1024):
                stream.write(block)
                size += len(block)
                if size > source["size_bytes"]:
                    raise RuntimeError("Download exceeds pinned source byte size")
                if size // (32 * 1024 * 1024) != (size - len(block)) // (32 * 1024 * 1024):
                    print(f"[download] {size}/{source['size_bytes']} bytes", flush=True)
        if partial.stat().st_size != source["size_bytes"] or sha(partial) != source["sha256"]:
            raise RuntimeError("Downloaded source size/SHA mismatch; partial retained")
        partial.rename(output)
        finish_source_metadata(source, output)
        print("[passed] Source and revision-specific license downloaded and verified")
    except Exception as exc:
        # Do not expose redirected signed URLs, headers or auth in errors.
        raise RuntimeError("Pinned source fetch failed: " + type(exc).__name__) from None


def build(spec, lock_path):
    source = child(spec["source"]["local_path"])
    if source.stat().st_size != spec["source"]["size_bytes"] or sha(source) != spec["source"]["sha256"]:
        raise RuntimeError("Pinned source validation failed before selection")
    output = child(spec["output_root"])
    if output.exists():
        raise RuntimeError("Frozen dataset output exists; do not overwrite or silently resample")
    cfg = spec["selection"]
    seed = cfg["seed"]
    buckets = defaultdict(lambda: defaultdict(list))
    seen, exclusions, raw_subjects = set(), Counter(), Counter()
    line_count = 0
    for index, raw in enumerate(source.open(encoding="utf-8"), 1):
        line_count = index
        text = " ".join(unicodedata.normalize("NFKC", raw).split())
        words = tokens(text)
        norm = " ".join(words)
        if not cfg["min_words"] <= len(words) <= cfg["max_words"]:
            exclusions["word_length"] += 1
            continue
        if sum(c.isascii() for c in text) / max(1, len(text)) < 0.95 or "http" in text.casefold() or " --" in text:
            exclusions["non_englishish_url_or_cli"] += 1
            continue
        content_sha = digest(norm)
        if content_sha in seen:
            exclusions["normalized_duplicate"] += 1
            continue
        seen.add(content_sha)
        subject, cell, labels = classify(words)
        row = {"source_line": index, "prompt": text, "content_sha256": content_sha,
               "source_text_sha256": digest(raw.rstrip("\r\n")), "subject": subject,
               "word_count": len(words), "length_bin": cell[0], "motion_tag": cell[1],
               "camera_tag": cell[2], "matched_subject_labels": labels}
        buckets[subject][cell].append((digest(f"{seed}:{content_sha}"), row))
        raw_subjects[subject] += 1
    near = NearIndex(cfg["near_duplicate_jaccard_threshold"])
    smoke = ROOT / "data/prompts/smoke_train.txt"
    smoke_prompts = smoke.read_text().splitlines()
    validation = json.loads((ROOT / "data/prompts/smoke_validation.json").read_text())
    smoke_prompts += [x["caption"] for x in validation["data"]]
    for text in smoke_prompts:
        near.add(shingles(tokens(text)))
    target = cfg["train_per_subject"] + cfg["dev_per_subject"] + cfg["final_test_per_subject"]
    chosen = defaultdict(list)
    for subject in cfg["subject_classes"]:
        queues = [deque(row for _, row in sorted(values, key=lambda item: item[0]))
                  for _, values in sorted(buckets[subject].items())]
        while len(chosen[subject]) < target and any(queues):
            for queue in queues:
                while queue:
                    row = queue.popleft()
                    features = shingles(tokens(row["prompt"]), cfg["near_duplicate_shingle_words"])
                    if near.duplicate(features):
                        exclusions["selected_or_smoke_lexical_near_duplicate"] += 1
                        continue
                    near.add(features)
                    chosen[subject].append(row)
                    break
                if len(chosen[subject]) == target:
                    break
        if len(chosen[subject]) != target:
            raise RuntimeError(f"Subject quota unavailable: {subject}; no silent redistribution")
        print(f"[selected] {subject}: {target}", flush=True)
    splits = {"train": [], "dev": [], "final-test": []}
    for subject, rows in chosen.items():
        rows.sort(key=lambda row: digest(f"split:{seed}:{row['content_sha256']}"))
        a, b = cfg["final_test_per_subject"], cfg["dev_per_subject"]
        splits["final-test"].extend(rows[:a])
        splits["dev"].extend(rows[a:a + b])
        splits["train"].extend(rows[a + b:])
    output.mkdir(parents=True)
    manifest = {"schema_version": 1, "status": "frozen", "dataset_version": spec["dataset_version"],
                "source": spec["source"], "source_actual_line_count": line_count,
                "selection": cfg, "selection_code_sha256": sha(Path(__file__)),
                "source_lock": file_entry(lock_path), "raw_subject_counts": dict(raw_subjects),
                "exclusion_counts": dict(exclusions), "splits": {},
                "leakage_check": {"normalized_overlap": 0, "lexical_jaccard_threshold": cfg["near_duplicate_jaccard_threshold"],
                                  "selected_to_selected_and_smoke": "all admitted rows checked using exact inverted-index shingle Jaccard",
                                  "semantic_near_duplicates": "not measured; lexical check does not guarantee semantic independence"},
                "evaluation_seeds": spec["evaluation_seeds"], "final_test_outputs_inspected": False}
    for name, rows in splits.items():
        rows.sort(key=lambda row: digest(f"order:{seed}:{row['content_sha256']}"))
        for index, row in enumerate(rows):
            row["id"] = f"formal-v1-{name}-{index:05d}"
        text_path, json_path = output / f"{name}.txt", output / f"{name}.jsonl"
        text_path.write_text("".join(row["prompt"] + "\n" for row in rows))
        json_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        entry = {"count": len(rows), "prompts": file_entry(text_path), "records": file_entry(json_path),
                 "subject_counts": dict(Counter(row["subject"] for row in rows)),
                 "length_counts": dict(Counter(row["length_bin"] for row in rows)),
                 "motion_counts": dict(Counter(str(row["motion_tag"]) for row in rows)),
                 "camera_counts": dict(Counter(str(row["camera_tag"]) for row in rows))}
        if name != "train":
            validation_path = output / f"{name.replace('-', '_')}_validation.json"
            write_json(validation_path, {"data": [{"caption": row["prompt"]} for row in rows]})
            entry["validation_json"] = file_entry(validation_path)
        manifest["splits"][name] = entry
    sets = [set(row["content_sha256"] for row in rows) for rows in splits.values()]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise RuntimeError("Cross-split normalized overlap")
    write_json(output / "manifest.json", manifest)
    print("[passed] Frozen train/dev/final-test:", {k: len(v) for k, v in splits.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch", "build"])
    parser.add_argument("--lock", type=Path, default=ROOT / "configs/prompt_source.lock.json")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    spec = json.loads(args.lock.read_text())
    if not args.execute:
        print(json.dumps({"status": "planned", "action": args.action, "source": spec["source"],
                          "output": spec["output_root"], "counts": {"train": 5000, "dev": 8, "final-test": 32},
                          "network_or_writes": False}, indent=2))
        return 0
    fetch(spec) if args.action == "fetch" else build(spec, args.lock.resolve())
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print("error:", str(exc), file=sys.stderr)
        raise SystemExit(2)
