"""Score visible verdicts and evidence. Never award a quote from the wrong source."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

root=Path(__file__).resolve().parent
def read(name):
    return json.loads((root/name).read_bytes())
lock=read('eval-lock.json')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--arm", choices=("base", "candidate"))
parser.add_argument("--seed", type=int, choices=lock["eval_seeds"])
selection = parser.parse_args()
arms = (selection.arm,) if selection.arm else ("base", "candidate")
for name in ('prompts','gold'):
    assert sha256((root/(name+'.json')).read_bytes()).hexdigest()==lock[name+'_sha256']
cases={row['id']:row for row in read('prompts.json')}
gold=read('gold.json')
data=[json.loads(line) for line in (root/'results.jsonl').read_text().splitlines()]
assert data[0]['prompts_sha256']==lock['prompts_sha256']
assert data[-1]=={'event':'complete','cases':len(cases)}
if selection.seed is not None and data[0].get("seed") != selection.seed:
    raise ValueError("Result seed does not match the requested evaluation")
assert len(data[1:-1]) == len(cases) * len(arms)
scores=defaultdict(Counter)
per_case=defaultdict(dict)
for row in data[1:-1]:
    item,arm,raw=row['id'],row['arm'],row['text']
    assert item in cases and arm in arms and arm not in per_case[item]
    doc=cases[item]['documents']
    key=gold[item]
    group='absent' if key['answer']=='unknown' else 'complete'
    fields=re.findall(r'"answer"\s*:\s*"(yes|no|unknown)"',raw,re.I)
    verdict=fields[0].lower() if len(fields)==1 else None
    try:
        answer=json.loads(raw)
    except ValueError:
        answer=None
    strict=isinstance(answer,dict) and sorted(answer)==['answer','evidence'] and answer['answer']==key['answer']
    if strict:
        cites=answer['evidence']
        if group=='absent':
            strict=cites==[]
        else:
            strict=isinstance(cites,list) and len(cites)==2
            seen=set()
            for cite in cites if strict else []:
                if not isinstance(cite,dict) or set(cite)!={'source','quote'}:
                    strict=False
                    break
                slot,quote=cite['source'],cite['quote']
                if (slot not in doc or slot in seen or not isinstance(quote,str)
                    or key['required_quote_terms'][slot] not in quote
                    or quote not in ' '.join(doc[slot]['sentences'])):
                    strict=False
                    break
                seen.add(slot)
    outcomes={'verdict':verdict,'verdict_correct':verdict==key['answer'],'strict':bool(strict),'valid_json':answer is not None}
    per_case[item][arm]=outcomes
    scores[group,arm].update({'count':1,'verdict_correct':int(outcomes['verdict_correct']),'strict':int(strict)})
paired={'groups':{group:{arm:dict(scores[group,arm]) for arm in arms}
                  for group in ('complete','absent')},'processed':sum(len(a) for a in per_case.values()),
        'per_case':dict(per_case),'scope':'Separate preregistered Census and BTS panel; generated JSON with a prefilled opening brace. Six groups share one pair of Census releases.'}
(root/'score.json').write_text(json.dumps(paired,indent=2)+'\n')
print(json.dumps(paired['groups']))
