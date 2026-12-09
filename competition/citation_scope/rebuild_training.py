"""Recreate the exact Halo input from the published SQuAD 2.0 question IDs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

SOURCE_SHA = "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002"
TRAIN_SHA = "c88aa4d4e36ece5f9a41b61f20087c9ec44eb71de805d227143b1dd262c1134d"
PROMPT = (
    "Answer the question using only the paragraph. If the paragraph does not directly "
    "establish the requested fact, set answer to null. Otherwise copy a short, exact span "
    "from the paragraph as the answer. Return only a JSON object with exactly one key, answer."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("squad_train", type=Path)
    parser.add_argument("source_map", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.squad_train.read_bytes()
    if sha256(source).hexdigest() != SOURCE_SHA:
        raise ValueError("Use the SQuAD 2.0 training file pinned in the dataset card.")
    metadata = [item for item in json.loads(args.source_map.read_bytes()) if item["split"] == "train"]
    assert len(metadata) == 96 and len({item["qid"] for item in metadata}) == 96
    selected = {item["qid"] for item in metadata}
    lookup = {
        question["id"]: (article["title"], paragraph["context"], question)
        for article in json.loads(source)["data"]
        for paragraph in article["paragraphs"]
        for question in paragraph["qas"]
        if question["id"] in selected
    }
    rows = []
    for item in metadata:
        article, context, question = lookup[item["qid"]]
        assert article == item["article"] and sha256(context.encode()).hexdigest() == item["context_sha256"]
        assert item["answerable"] == (not question["is_impossible"])
        answer = None
        if item["answerable"]:
            spans = {
                span["text"]
                for span in question["answers"]
                if 1 <= len(span["text"].split()) <= 8
                and context[span["answer_start"] : span["answer_start"] + len(span["text"])] == span["text"]
            }
            answer = min(spans, key=lambda text: (len(text.split()), len(text), text))
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": PROMPT + "\nParagraph: " + context + "\nQuestion: " + question["question"]},
                    {"role": "assistant", "content": json.dumps({"answer": answer}, ensure_ascii=False, separators=(",", ":"))},
                ],
                "effort": "low",
                "images": [],
            }
        )
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    if sha256(data).hexdigest() != TRAIN_SHA:
        raise ValueError("Reconstructed data do not match the original Halo input.")
    with args.output.open("xb") as output:
        output.write(data)
    print(f"Verified {len(rows)} original training rows.")


if __name__ == "__main__":
    main()
