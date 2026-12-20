set -eu
cd "$(dirname "$0")/.."
exec python3 -u -c 'import sys; sys.path.insert(0, "scripts"); from run_experiment import CONFIG, run; from fedmr_2026.config import DATA; d = DATA.parent / "Natural_Science"; CONFIG.update(dataset=None, train_file=d/"train/data.jsonl", validation_file=d/"validation/data.jsonl", eval_file=d/"test/data.jsonl", metrics="natural_science_metrics.jsonl"); run()'
