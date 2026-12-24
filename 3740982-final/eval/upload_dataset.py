"""Upsert the labeled RAG dataset into the live Langfuse project."""
import json
import sys
import uuid
from time import sleep

import httpx
from langfuse.api.core.api_error import ApiError
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ROOT, Settings
from src.observability import live_client

DATASET_NAME = "final-3740982-rag-eval"


def export_dataset(path):
    data = json.loads((ROOT / "eval/rag_eval_dataset.json").read_text())
    payload = {
        "name": DATASET_NAME, "description": "36 размеченных инженерных запросов",
        "items": [{"id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{DATASET_NAME}/{item['query_id']}")),
                   "input": {"query": item["query"]},
                   "expectedOutput": {"relevant_doc_ids": item["relevant_doc_ids"],
                                      "expected_facts": item["expected_facts"]},
                   "metadata": {"query_id": item["query_id"], "category": item["category"],
                                "difficulty": item["difficulty"]}, "status": "ACTIVE"}
                  for item in data]}
    path.mkdir(parents=True, exist_ok=True)
    (path / "langfuse_rag_dataset.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return payload


def main():
    client = live_client()
    if client is None:
        raise SystemExit("Configure Langfuse credentials before uploading.")
    payload = export_dataset(Settings().artifacts_dir)
    client.create_dataset(name=payload["name"], description=payload["description"])
    existing = {item.id for item in client.get_dataset(payload["name"]).items}
    for item in payload["items"]:
        if item["id"] in existing:
            continue
        for attempt in range(3):
            try:
                client.create_dataset_item(dataset_name=payload["name"], id=item["id"],
                                           input=item["input"], expected_output=item["expectedOutput"],
                                           metadata=item["metadata"], status=item["status"])
                break
            except (ApiError, httpx.TransportError) as exc:
                if attempt == 2 or isinstance(exc, ApiError) and exc.status_code < 500:
                    raise
                sleep(2 ** attempt)
    client.flush()
    dataset = client.get_dataset(payload["name"])
    assert {item.id for item in dataset.items} == {item["id"] for item in payload["items"]}
    print(f'Verified {len(dataset.items)} items in {DATASET_NAME}')


if __name__ == "__main__":
    main()
