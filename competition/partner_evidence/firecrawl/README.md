# Using public field definitions to test table-aware answers

The assistant has to answer from the tables a user selected. It also has to know what each selected field means. An annual payroll field can use thousands of dollars even when the user asks for dollars. Firecrawl fetched public documentation for our synthetic business and electricity questions. We extracted field names, definitions and units, then generated fictional table values locally.

## What changed with definitions

We gave the same Qwen3-4B R2 adapter 12 synthetic Census questions twice. The questions, tables, selected scope, model weights and decoding stayed fixed. One arm also saw four field definitions taken from the Firecrawl result.

| Check | Without definitions | With definitions |
| --- | ---: | ---: |
| Strictly correct | 3/12 | 10/12 |
| Correct numeric answer | 0/6 | 4/6 |
| Correct refusal | 3/6 | 6/6 |
| Responses cut off | 0/12 | 0/12 |

Seven answers recovered. Two answerable employee-minus-establishment questions still failed. The same four definitions appear in the Census JSON, which produced byte-identical prompts. This experiment measures the value of providing the field dictionary. [Census field page](https://api.census.gov/data/2023/cbp/variables.html) · [Census JSON](https://api.census.gov/data/2023/cbp/variables.json)

## What Firecrawl contributed

Firecrawl supplied a common text input for the extraction step. To test that route on a second source, we fetched the EIA electricity glossary directly as HTML and through Firecrawl as Markdown. Four selected definitions matched after whitespace normalization. The direct response held 146,156 bytes of HTML. Firecrawl returned 86,668 bytes of Markdown and used one anonymous credit. The one observed request took 2.39 seconds directly and 4.08 seconds through Firecrawl. [EIA electricity glossary](https://www.eia.gov/tools/glossary/?id=electricity)

The business and electricity topics also produced separate synthetic transfer tests. Comparing the base model with its adapter, the Census test rose from 0 to 13 fully correct pairs out of 24 on H100. The electricity test rose from 5 to 9 out of 64 on A800. Those two comparisons measure adapter transfer on the derived tasks. [EIA API documentation](https://www.eia.gov/opendata/documentation.php)

## Verify the Census result

Run `python3 verify.py` from the replay bundle. It checks the prompt and output digests, then derives each expected answer from the fictional values, selected tables and arithmetic. It scores all 24 saved responses. Reproducing the original generation also requires the matching Qwen adapter and decoding setup.
