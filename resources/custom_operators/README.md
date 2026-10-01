# custom_operators — project-local DataOS operators

This directory keeps reusable operator source without editing or reinstalling the
`dataos-operator` package. A Worker can implement an operator for an Evolution Plan;
system revisions copy the declared source into an inactive Harness snapshot for validation.
After a recorded adoption, subsequent invocations receive the selected snapshot's plugin
directories through invocation-local `DATAOS_OPERATOR_PLUGINS`.

The plugin loader scans top-level `.py` files for `DataOperator` subclasses, which then
appear in `dataos_operator.catalog()` / `usage()` and can be used by name in recipes.
Every executable source in a Harness snapshot must be declared and checksummed; editing
this source library alone does not change the active Harness.

## Why this exists

When the Worker encounters a task the available operators cannot express (for example,
keeping rows whose `output` is a valid function call), it can implement reusable logic.
The Evolver specifies the revision and validation; the Leader can later plan with the
adopted operator by name. The Maintainer retains its version and supporting evidence
in the Environment Data Layer so reuse across runs keeps its provenance.

## How to add one

Read the framework's own guide for the exact contract:

```bash
python -c "import dataos_operator as o; print(o.guide())"   # "Writing your own operator" section
```

In short: subclass the family base (`SelectorOperator` / `MapperOperator` /
`EvaluatorOperator` / …) from `dataos_operator.core.contracts`, set a class attribute
`operator_name`, write a docstring (one-line summary + `Implementation:` + `Dependency:`),
and implement the family's one abstract method (`select` / `map_record` / …). Drop the
`.py` file here. Files starting with `_` are treated as helper modules (not scanned); a
name that collides with a built-in is ignored; an import-broken file is skipped.

## Provided

- **`function_call_filter.py`** — `function_call_filter` (selector): keep only rows whose
  `output` parses as a valid `[{"name","arguments"}]` function-call list. The operator BFCL
  needed — reuse it for tool-calling benches instead of re-writing a filter.
