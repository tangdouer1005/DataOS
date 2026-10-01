# Operator documentation

The operator framework supports reusable data transformations and observed signals used by
DataOS Task and Evolution Plans.

- [Architecture](architecture.md): dataset access, operator families and processing metadata.
- [Operator interfaces](operators.md): implemented evaluators, mappers, mixers and selectors.
- [Image operators](image_operators.md): image fields, operations and processing order.
- [Multimodal curation](curation_operators.md): indexed datasets and Curation-Bench integration.

Use `dataos_operator.catalog()` to discover the available operators and
`dataos_operator.usage(name)` for their parameters and dependency requirements. See the
[package README](../README.md) for installation and dataset access.
