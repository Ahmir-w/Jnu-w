# FedMR: Federated Memory Refinement for Resource-Constrained On-Device LLM Inference

FedMR evaluates nine memory-augmented inference scenarios on dialogue data. Scene 8 trains a federated memory scorer and a resource-aware selection policy. The experiment reports perplexity (PPL) for each scene and records training rewards and costs for each client.

## Requirements

- Python 3.10 or later and PyTorch 2.0 or later
- An LLM gateway with model discovery, tokenization, and next-token probabilities
- Local MPNet weights for the default memory encoder
- An optional GPU for embedding and model operations

Run the following commands from the `FedMR-2026/` directory.

```bash
python3 -m pip install -r requirements.txt
python3 scripts/test_federated_privacy.py
```

The offline tests check clipping, noise injection, weighted aggregation, and reuse of cached updates. They do not require a running gateway or a dataset.

## Project Structure

```text
FedMR-2026/
├── README.md
├── requirements.txt
├── scripts/
│   ├── run_experiment.py
│   ├── run_natural_science.sh
│   ├── federated_round.py
│   └── test_federated_privacy.py
└── src/fedmr_2026/
    ├── __init__.py
    ├── config.py
    ├── experiment.py
    ├── llm_client.py
    ├── builder.py
    ├── memory.py
    ├── models.py
    ├── federated.py
    ├── feedback.py
    ├── state.py
    ├── reward.py
    ├── selection.py
    ├── inference.py
    ├── training.py
    ├── baselines.py
    ├── system.py
    └── plots.py
```

The entry points are in `scripts/`. The implementation and experiment settings are in `src/fedmr_2026/`.

## Dataset

Set `DATA` in `src/fedmr_2026/config.py` to the category directory. The default category is `Arts_and_Entertainment`. Only the selected category needs to be present.

```text
dataset_category/
├── Arts_and_Entertainment/
│   ├── train/data.jsonl
│   ├── validation/data.jsonl
│   └── test/data.jsonl
├── Business_and_Finance/
│   ├── train/data.jsonl
│   ├── validation/data.jsonl
│   └── test/data.jsonl
├── Business_Marketing/
│   ├── train/data.jsonl
│   ├── validation/data.jsonl
│   └── test/data.jsonl
├── Math/
│   ├── train/data.jsonl
│   ├── validation/data.jsonl
│   └── test/data.jsonl
└── Natural_Science/
    ├── train/data.jsonl
    ├── validation/data.jsonl
    └── test/data.jsonl
```

Each UTF-8 JSONL record contains one complete conversation on a single line.

```json
{"category":"Natural_Science","conversation":[{"human":"What causes tides?"},{"assistant":"The gravitational pull of the Moon and the Sun."}]}
```

Training conversations populate local memory banks. Validation conversations provide policy feedback and guide the choice of the Scene 9 fusion weight. Final testing uses held-out conversations and disables feedback updates.

To use a single input file, set `CONFIG["dataset"]` to its path and set `train_file`, `validation_file`, and `eval_file` to `None`. The loader splits records in input order at the rounded 70% and 79% boundaries. It rejects overlapping conversations across splits.

Dataset references

- ShareGPT: https://huggingface.co/datasets/shareAI/ShareGPT-Chinese-English-90k
- Chinese-Alpaca: https://github.com/LC1332/Chinese-alpaca-lora
- Chinese Medical Dialogue Data / ChineseMDD-style corpus: https://www.aclweb.org/anthology/2020.acl-main.635/

## Execution Order

1. Load the configuration, validate the data splits, and discover the gateway model.
2. Build or restore the training memory bank and encode the validation conversations.
3. Partition the data among clients and run the nine scenes in the original order.
   - Scene 1: Native LLM without external memory
   - Scene 2: Full external memory bank
   - Scene 3: Offline subset selection
   - Scene 4: Online-immediate selection
   - Scene 5: Online-batch selection
   - Scene 6: Random selection
   - Scene 7: Heuristic merge compression
   - Scene 8: Federated memory refinement (FedMR)
   - Scene 9: MLP Memory (MLPM)
4. During Scene 8, update local scores, aggregate perturbed scorer updates, and train the selection policy before evaluating the held-out test set.
5. Print the nine PPL scores and write the configured metrics. Run the plotting script separately to visualize reward and cost.

## Running

Edit `src/fedmr_2026/config.py` before launching the experiment. The main script reads its settings from this file and takes no experiment flags.

| Setting | Default | Purpose |
|---|---|---|
| `DEFAULT_BASE_URL` | `http://219.222.20.79:30578` | Shared inference gateway |
| `model` | `None` | Discover the model or specify its exact gateway ID |
| `MPNET_DIR` | Empty string | Search local paths, including `models/all-mpnet-base-v2/` |
| `fed_backbone` | `None` | Optionally use a local causal model for hidden-state encoding |
| `fed_devices` | 4 | Requested number of federated clients |
| `max_memory_units` | 100000 | Maximum local memory units per client |
| `subset_size` | 15000 | Maximum active subset size |
| `policy_epochs` | 4 | Policy training epochs |
| `fed_budget` | 30 | Cost budget per selection action |
| `fusion` | 0.5 | Weight assigned to the kNN probability |
| `answer_limit` | 0 | Score complete answers |
| `fed_only` | `False` | Set to `True` to run only Scene 8 |

For a first connection check, set `check_api=True`, run the main script, and confirm that it prints `[API PASS]`. Restore `check_api=False` before starting the full experiment.

```bash
nohup python3 -u scripts/run_experiment.py > fedmr.log 2>&1 &
```

For the Natural Science example, place `Natural_Science/` alongside the directory selected by `DATA`. The launcher selects its three splits and writes `natural_science_metrics.jsonl`.

```bash
bash scripts/run_natural_science.sh
```

For distributed aggregation, set `exchange` to the same new shared directory on every host. Start the coordinator first.

```bash
python3 scripts/federated_round.py
```

On each client, set `server=False`, assign a unique `edge_id` from 0 to 3 for a four-client run, and use separate local data shards and metrics files. Start `scripts/run_experiment.py` on each client. Distributed mode runs Scene 8 only. The default single-process experiment needs no separate coordinator.

## Outputs

The background command writes the terminal output to `fedmr.log`. The final summary reports PPL to four decimal places in scene order. The metrics file stores one JSON event per line. Filter by `stage=result` for final scores and `stage=train` for policy feedback.

Generate the reward and cost figure from a single run containing Scene 8 training events.

```bash
mkdir -p outputs
python3 src/fedmr_2026/plots.py fedmr_metrics.jsonl outputs/reward_cost.png
```

```text
FedMR-2026/
├── fedmr.log
├── fedmr_metrics.jsonl
├── .vldb-r3-15-memory-<fingerprint>.sqlite3
└── outputs/
    └── reward_cost.png
```

The metrics file appends events across runs. Choose a fresh metrics filename for independent training curves. Use a new checkpoint when replacing model weights at the same path.

## Notes

- The gateway must support `GET /v1/models`, `POST /tokenize`, and token-level probabilities through `POST /completion` or `POST /v1/completions`. Set `FEDMR_API_KEY` in the environment if authentication is required.
- Four logical clients share the gateway. The gateway controls backend routing. The default endpoint uses plain HTTP and receives conversation prefixes. Use a trusted network or configure a secure endpoint.
- The encoder loads local weights offline. The archive excludes datasets, model weights, credentials, and generated outputs.
- Set `continual=True` and supply a separate `online_file` for single-process continual learning. Set `follow=True` to wait for appended records. This mode does not produce the nine-scene test summary.
- Without a power sensor, energy is estimated using `fed_watts`. Process memory measurements exclude the remote inference service.
