# Data preparation

The Worker executes a Task Plan's Data Spec against the configured input pool. A Data Spec
identifies source versions, operator dependencies and output requirements. Actual inputs,
operator settings, row counts and output paths are recorded with the execution.

## Discover operators

```python
import dataos_operator as operators

print(operators.catalog())
print(operators.usage("openai_message_mapper"))
print(operators.usage("random_sample_selector"))
```

The catalog reports available operators, parameters and dependency requirements. Operator
families include evaluators, generators, mappers, mixers, clusterers, reweighters, refiners
and selectors. See [the operator documentation](../../src/operator/docs/README.md).

## Load and transform a source

```python
from dataos_operator import Dataset
from dataos_operator.operators.mapper.openai_message_mapper import OpenAIMessageMapper
from dataos_operator.operators.mapper.alpaca_mapper import AlpacaMapper
from dataos_operator.operators.mapper.field_project_mapper import FieldProjectMapper

source = Dataset.from_local("/data/pool/source.jsonl", source_name="source")
messages = OpenAIMessageMapper(
    source_format="qa", query_key="question", answer_key="answer"
).run(source)
alpaca = AlpacaMapper(source_format="messages").run(messages)
output = FieldProjectMapper(
    keep_fields=["instruction", "input", "output"], strict=False
).run(alpaca)
output.save_local("/runs/experiment/train.jsonl")
```

Set the field mapping to match the source schema. Normalize each source to the intended
training schema before mixing. A final projection keeps the intended fields explicit;
Alpaca uses `instruction`, `input`, `output`, while ShareGPT uses `conversations`.

`Dataset.from_local()` reads local files; `Dataset.from_hf()` and `Dataset.from_source()`
provide Hugging Face access. `Dataset.from_disk()` loads saved Arrow data. Records retain
source metadata, and operator outputs expose their processing metadata.

## Selection and mixing

Selectors filter or rank records; mixers combine sources. Selection parameters are task-plan
decisions. Record seeds when using stochastic operations so the selected rows can be reproduced.
Curation-Bench requires exactly 10,000 source records and keeps the source row identities used
by the official submission. Its multimodal path uses `DatasetView` to select indices without
materializing images before export.

Keep training, evaluation and diagnostic data roles explicit. For PostTrainBench, prepare the
fixed pool with all seven evaluation reference sets using the
[decontamination command](../../README.md#ptb-data-decontamination).

## Storage and provenance

Use `save_local()` for JSONL/JSON/CSV and `save_to_disk()` for Arrow storage. A completed data
execution records source references, configuration, row counts, artifact paths, status and
errors. Register reusable dataset versions through the Environment Data Layer and associate
them with the producing execution. Reuse keeps these links rather than treating a native path
as a version identity.
