# Neirograph: Graph-Based Continual Learning (Go)

Neirograph is a minimal, interpretable continual learning demo. Memory is modeled as a graph of state vertices with color-coded paths for tasks. New tasks are added as new paths of their own color; previously learned paths remain frozen, preventing forgetting.

## Features

- Memory graph with multi-dimensional edge weights and per-task colors
- Shortest-path routing (Bellman–Ford) with attention `exp(-β * cost)`
- Perceptron training per task adds a new color-coded path
- Accuracy metrics across tasks to confirm no catastrophic forgetting
- JSON export of the model, including attention and shared-layer config
- Optional HTTP server for export and simple finetuning

## Quick Start

```bash
go mod tidy
go run ./cmd/neirograph -cmd=experiment
```

This prints per-task accuracies and writes `model_export.json`.

## CLI and Server

Run a one-off export:

```bash
go run ./cmd/neirograph -cmd=export
```

Start the HTTP server:

```bash
go run ./cmd/neirograph -cmd=serve
```

Endpoints:
- `GET /export` — JSON export of graph, edges, attention, and shared config
- `GET /metrics` — per-task accuracies
- `POST /finetune?name=<name>&color=<color>` — adds a new synthetic task and trains it

## Tests

```bash
go test ./...
```

The `internal/trainer` tests ensure accuracy on the first task does not drop after training additional tasks, and validate input-dependent routing and attention.

## Project Structure

- `internal/graph` — graph, edges, cost, attention, Bellman–Ford (and input-dependent variant)
- `internal/dataset` — synthetic linear tasks and UCI loader (`banknote`)
- `internal/trainer` — perceptron trainer, path addition, metrics
- `internal/export` — JSON export helpers
- `cmd/neirograph` — CLI and HTTP server

## Datasets

- Synthetic linearly separable tasks are generated on demand.
- UCI `banknote` dataset is included in `data/banknote.csv` (binary classification).

## Notes and Roadmap

- This is a demonstration using a perceptron and single-edge path per task.
- Can be extended to multi-edge paths, richer decoders, and dynamic routing.
- Future work: add BWT/FWT metrics, visualize active paths, and support more datasets.

## License

MIT License. See `LICENSE` for details.