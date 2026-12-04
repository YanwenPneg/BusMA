# BusMA

## Experiment scripts

```bash
python -m pip install -e '.[research]'
cp .env.example .env
# Set the credentials for the script you intend to run in .env.

python tasks/solve_new.py --data_file /path/to/data.json --index 0 --original-tools
python -m bus_agents.Main_gaia --set-to-run validation --concurrency 1 --original-tools
```

Batch runs with scoring use Bash, GNU Parallel, and the scoring dependencies.

```bash
python -m pip install -e '.[scoring]'
DATA_FILE=/path/to/data.json bash tasks/algopuzzlevqa/Bus.sh
```

[AlgoPuzzleVQA](tasks/algopuzzlevqa/Bus.sh) · [CLEVR-Math](tasks/clevr-math/Bus.sh) · [Game of 24](tasks/gameof24/Bus.sh) · [MathVista](tasks/mathvista/Bus.sh) · [Omni-MATH](tasks/omni-math/Bus.sh)
