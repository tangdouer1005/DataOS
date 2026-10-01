# DataOS Operator

`dataos-operator` provides data processing operators for the DataOS Runtime Layer. The package
includes dataset access, operator discovery and reusable evaluators, generators, mappers,
mixers, clusterers, reweighters, refiners and selectors.

## Installation

Install the DataOS workspace from the repository root:

```bash
uv sync
```

Optional dependencies are available for image processing and local-model operators:

```bash
uv sync --package dataos-operator --extra image --extra llm
```

Execution environments must contain the dependencies of the operators selected by the Task
Plan. Package versions are declared in the environment configuration.

## Dataset and operators

```python
from dataos_operator import Dataset
from dataos_operator.operators.selector.length_filter import LengthFilter

dataset = Dataset.from_local("/data/source.jsonl", source_name="source")
selected = LengthFilter(text_key="text", min_length=80, max_length=2000).run(dataset)
selected.save_local("/runs/experiment/selected.jsonl")
print(len(selected), dict(selected.metadata))
```

Records are Python mappings and retain heterogeneous fields. `Dataset.from_local()` reads
JSONL/JSON/CSV; `Dataset.from_hf()` and `Dataset.from_source()` load Hugging Face sources.
`save_to_disk()` and `from_disk()` provide Arrow storage. Source names and processing metadata
remain available for provenance recording.

For large multimodal curation, `DatasetView` retains source row indices and derived columns,
so image content can remain in the original Arrow dataset until the selected rows are exported.
See [curation operators](docs/curation_operators.md).

## Discover available operators

```python
import dataos_operator as operators

print(operators.catalog())
print(operators.usage("length_filter"))
```

Catalog entries describe operator names, categories, parameters and dependencies. A description
specifies whether the implementation is rule-based, uses a local model or calls an online
service. Operators run through their family-specific interface and produce datasets or observed
signals for subsequent processing.

Hugging Face access supports explicit schema mapping:

```python
from dataos_operator import Dataset

dataset = Dataset.from_source(
    "hf://openai/gsm8k",
    name="main",
    split="train",
    field_map={"text": "question", "answer": "answer"},
    target_regex=r"####\s*(.+)$",
)
dataset.save_local("/data/gsm8k.jsonl")
```

## Runtime integration

The Worker applies the operators declared by a Task Plan and records realized inputs,
configuration, outputs and status. Online training operators are exposed through the
`dataos_train.online_ops` entry-point group and execute through the training backend's
select/reweight/step hook protocol.

Custom operators for a system revision are copied into a candidate Harness snapshot.
Invocation-local `DATAOS_OPERATOR_PLUGINS` selects that snapshot's plugin directories; source
files are declared and checksummed. Adoption activates the validated version for later calls.

## Documentation

- [Operator documentation](docs/README.md)
- [Architecture](docs/architecture.md)
- [Operator interfaces](docs/operators.md)
- [Image operators](docs/image_operators.md)
- [Multimodal curation](docs/curation_operators.md)
