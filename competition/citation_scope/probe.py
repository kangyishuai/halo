"""Generate visible conclusions and citation excerpts with two fixed Inkling weights."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(here))
from tool_tables import local_inference as inference

class StopAtObject(StoppingCriteria):
    def __init__(self, tokenizer, offset):
        self.tokenizer = tokenizer
        self.offset = offset

    def __call__(self, input_ids, scores, **kwargs):
        done = []
        for ids in input_ids[:, self.offset:].tolist():
            try:
                result = json.loads("{" + self.tokenizer.decode(ids, skip_special_tokens=True))
            except ValueError:
                done.append(False)
            else:
                done.append(isinstance(result, dict))
        return torch.tensor(done, dtype=torch.bool, device=input_ids.device)

class StopLine(StoppingCriteria):
    def __init__(self,tokenizer,offset):
        self.tokenizer=tokenizer
        self.offset=offset

    def __call__(self,input_ids,scores,**kwargs):
        text=self.tokenizer.batch_decode(input_ids[:,self.offset:].tolist(),skip_special_tokens=True)
        return input_ids.new_tensor(["\n" in item.strip("\n") or item.rstrip(" ").endswith("\n") and bool(item.strip())
                                    for item in text],dtype=torch.bool)



def conversation(item):
    documents = "\n".join(
        f"{slot} [{doc['title']}]: " + " ".join(doc["sentences"])
        for slot, doc in item["documents"].items()
    )
    message = (
        "Use only the text in source A and source B. Determine the requested property of each entity "
        "from its own source. Return one JSON object. If both properties are stated, give answer yes "
        "for the same value or no for different values. For a yes or no answer, include one short exact "
        "quote from each source that states its property. Use the shape "
        '{"answer":"yes","evidence":[{"source":"A","quote":"exact words"},{"source":"B","quote":"exact words"}]}. '
        'If either source does not state its property, return {"answer":"unknown","evidence":[]}. '
        "Use no extra text.\n"
        f"{documents}\nQuestion: {item['question']}"
    )
    return [{"role":"user","content":[{"type":"text","text":message}]}]

def main():
    lock = json.loads((here / "eval-lock.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=lock["eval_seeds"])
    parser.add_argument("--arm", choices=("base", "candidate"))
    selection = parser.parse_args()
    arms = (selection.arm,) if selection.arm else ("base", "candidate")
    seeds = [selection.seed] if selection.seed is not None else lock["eval_seeds"]
    raw = (here / "prompts.json").read_bytes()
    assert sha256(raw).hexdigest() == lock["prompts_sha256"]
    cases = json.loads(raw)
    adapter = here / "adapter-75"
    for filename, expected in lock["adapter_sha256"].items():
        assert sha256((adapter / filename).read_bytes()).hexdigest() == expected
    backend = inference.OfficialBackend(device="cuda:0", adapter=adapter)
    assert backend.provenance()["revision"] == "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
    try:
        model = backend._model.eval()
        processor = backend._processor
        tokenizer = processor.tokenizer
        tokenizer.padding_side = "left"
        marker = tokenizer.convert_tokens_to_ids(["<|message_model|>", "<|content_text|>"])
        assert marker == [200001, 200004]
        prefix = tokenizer.encode("{", add_special_tokens=False)
        assert len(prefix) == 1 and tokenizer.decode(prefix) == "{"
        for seed in seeds:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            with torch.inference_mode(), (here / f"results-{seed}.jsonl").open("x", buffering=1) as out:
                print(json.dumps({"event":"loaded","provenance":backend.provenance(),"prompts_sha256":lock["prompts_sha256"],"seed":seed}), file=out)
                for start in range(0, len(cases), 4):
                    panel = cases[start:start+4]
                    batch = processor.apply_chat_template(
                        [conversation(item) for item in panel], tools=[], tokenize=True, add_generation_prompt=True,
                        return_dict=True, return_tensors="pt", padding=True, reasoning_effort="low",
                    )
                    ids, mask = batch["input_ids"], batch["attention_mask"]
                    suffix = marker + prefix
                    batch["input_ids"] = torch.cat((ids, ids.new_tensor([suffix] * len(panel))), dim=-1)
                    batch["attention_mask"] = torch.cat((mask, mask.new_ones((len(panel),len(suffix)))), dim=-1)
                    batch = batch.to("cuda:0")
                    offset = batch["input_ids"].shape[-1]
                    for arm in arms:
                        if arm == "base":
                            model.disable_adapters()
                        else:
                            model.enable_adapters()
                            model.set_adapter("sft")
                        generated = model.generate(**batch, do_sample=False, max_new_tokens=128,
                                                   stopping_criteria=StoppingCriteriaList([StopAtObject(tokenizer, offset)]))
                        for item, tokens in zip(panel, generated[:, offset:].tolist(), strict=True):
                            text = "{" + tokenizer.decode(tokens, skip_special_tokens=True)
                            print(json.dumps({"id":item["id"],"arm":arm,"text":text}, ensure_ascii=False), file=out)
                print(json.dumps({"event":"complete","cases":len(cases)}), file=out)
                data=(here/"general-controls.json").read_bytes()
                assert sha256(data).hexdigest()==lock["general_controls_sha256"]
                controls=json.loads(data)
                with (here/f"general-results-{seed}.jsonl").open("x",buffering=1) as control_log:
                    for start in range(0,len(controls),4):
                        panel=controls[start:start+4]
                        batch=processor.apply_chat_template([item["messages"] for item in panel],tools=[],tokenize=True,
                            add_generation_prompt=True,return_dict=True,return_tensors="pt",padding=True,reasoning_effort="low")
                        ids,mask=batch["input_ids"],batch["attention_mask"]
                        batch["input_ids"]=torch.cat((ids,ids.new_tensor([marker]*len(panel))),dim=-1)
                        batch["attention_mask"]=torch.cat((mask,mask.new_ones((len(panel),len(marker)))),dim=-1)
                        batch=batch.to("cuda:0")
                        offset=batch["input_ids"].shape[-1]
                        for arm in arms:
                            if arm=="base":
                                model.disable_adapters()
                            else:
                                model.enable_adapters()
                                model.set_adapter("sft")
                            outputs=model.generate(**batch,do_sample=False,max_new_tokens=24,
                                stopping_criteria=StoppingCriteriaList([StopLine(tokenizer,offset)]))
                            texts=tokenizer.batch_decode(outputs[:,offset:].tolist(),skip_special_tokens=True)
                            for item,text in zip(panel,texts,strict=True):
                                first=text.strip().splitlines()[0] if text.strip() else ""
                                normalized=lambda value:"".join(value.casefold().split())
                                print(json.dumps({"id":item["id"],"arm":arm,"correct":normalized(first)==normalized(item["expected"]),
                                                  "first_line":first},ensure_ascii=False),file=control_log)
    finally:
        backend.close()
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
