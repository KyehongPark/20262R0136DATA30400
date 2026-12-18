#!/usr/bin/env python
"""Record the provenance of a pretrained checkpoint before it is used.

Course rule (Q&A 1): a public checkpoint may be used only if its documentation
shows it was not trained on Amazon data for a downstream task (QA, retrieval,
...). Amazon text inside a general pre-training corpus (MLM / RTD) is allowed.

This script does not decide that by itself; it collects the machine-readable
part of the evidence (exact commit, declared datasets, base model, tags, head
type) so the report and README can cite the exact checkpoint that was used.

Usage (from the repository root, CPU, needs internet to the Hugging Face Hub):
    python scripts/check_plm_provenance.py google/electra-base-discriminator
    python scripts/check_plm_provenance.py microsoft/deberta-v3-base
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, model_info

SUSPICIOUS = ("amazon", "esci", "aqa", "amazonqa", "product", "review", "msmarco", "ms_marco",
              "sentence-transformers", "embedding-data", "s2orc", "quora")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    repo_id = sys.argv[1]
    info = model_info(repo_id)
    card = info.card_data.to_dict() if info.card_data is not None else {}
    with open(hf_hub_download(repo_id, "config.json", revision=info.sha)) as f:
        cfg = json.load(f)
    datasets = card.get("datasets") or []
    base_model = card.get("base_model")
    tags = list(info.tags or [])
    hits = sorted({w for w in SUSPICIOUS
                   for field in [*datasets, *tags, str(base_model or "")]
                   if w in str(field).lower()})
    record = {
        "repo_id": repo_id,
        "commit_sha": info.sha,
        "last_modified": str(info.last_modified),
        "pipeline_tag": info.pipeline_tag,
        "license": card.get("license"),
        "card_datasets": datasets,
        "card_base_model": base_model,
        "tags": tags,
        "config_model_type": cfg.get("model_type"),
        "config_architectures": cfg.get("architectures"),
        "task_head_in_config": any(a.endswith(("ForSequenceClassification", "ForQuestionAnswering",
                                               "ForTokenClassification")) for a in
                                   (cfg.get("architectures") or [])),
        "suspicious_terms_in_metadata": hits,
    }
    out = Path("outputs/logs") / "plm_provenance_{}.json".format(repo_id.replace("/", "__"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    print(json.dumps(record, indent=2, default=str))
    print("-> written to {}".format(out))
    print("Metadata check: {}".format(
        "no declared fine-tuning data, no task head, no suspicious terms"
        if not (datasets or base_model or hits or record["task_head_in_config"])
        else "REVIEW BY HAND: see card_datasets / card_base_model / suspicious terms / head"))


if __name__ == "__main__":
    main()
