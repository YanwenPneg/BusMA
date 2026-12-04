# Reproducing the BusMA experiments

> [!IMPORTANT]
> The original hosted versions of **DeepSeek-V3** and **Gemini 2.5 Flash** (backbones) and **Gemini 2.0 Flash** (vision for the DeepSeek runs) have been retired. The old Gemini 2.5 Flash API name can still return a response from a replacement model. For new runs, set `BUSMA_MODEL` to a model your endpoint currently serves and record the exact model IDs used for generation, vision and scoring. Scores can differ from the paper. [Google model lifecycle](https://ai.google.dev/gemini-api/docs/deprecations) · [DeepSeek API changes](https://api-docs.deepseek.com/updates/)

Create and activate the environment, install `.[research,scoring]`, and configure `.env` as described in the [installation guide](../README.md#installation). Run the commands below from the BusMA repository root. For a first run, the [homepage examples](../README.md#paper-and-experiments) take you from input through scoring for both experiments. The paper reports 200 items per benchmark in Table 3 and 165 GAIA validation questions in Table 4. [Published paper, §4](https://aclanthology.org/2026.aacl-long.31.pdf#page=5)

## Table 3 · Benchmark runs

| Domain | Benchmark | Run and score | Score existing predictions |
| --- | --- | --- | --- |
| Visual reasoning | [AlgoPuzzleVQA](algopuzzlevqa/data/) | [Bus.sh](algopuzzlevqa/Bus.sh) · [gemini.sh](algopuzzlevqa/gemini.sh) | [Score](algopuzzlevqa/calculate_score.py) |
| Visual reasoning | [Hallusion-VD](hallusion-vd/data/) | [gemini.sh](hallusion-vd/gemini.sh) | [Score](hallusion-vd/calculate_score.py) |
| Visual reasoning | [PuzzleVQA](puzzlevqa/data/) | [gemini.sh](puzzlevqa/gemini.sh) | [Score](puzzlevqa/calculate_score.py) |
| Visual reasoning | [VQA 2.0](vqav2/data/) | [gemini.sh](vqav2/gemini.sh) | [Score](vqav2/calculate_score.py) |
| Mathematical reasoning | [CLEVR-Math](clevr-math/data/) | [Bus.sh](clevr-math/Bus.sh) · [gemini.sh](clevr-math/gemini.sh) | [Score](clevr-math/calculate_score.py) |
| Mathematical reasoning | [Game of 24](gameof24/data/) | [Bus.sh](gameof24/Bus.sh) · [gemini.sh](gameof24/gemini.sh) | [Score](gameof24/calculate_score.py) |
| Mathematical reasoning | [MathVista](mathvista/data/) | [Bus.sh](mathvista/Bus.sh) · [gemini.sh](mathvista/gemini.sh) | [Score](mathvista/calculate_score.py) |
| Mathematical reasoning | [Omni-MATH](omni-math/data/) | [Bus.sh](omni-math/Bus.sh) · [gemini.sh](omni-math/gemini.sh) | [Score](omni-math/calculate_score.py) |
| Knowledge retrieval | [GPQA](gpqa/data/) | [gemini.sh](gpqa/gemini.sh) | [Score](gpqa/calculate_score.py) |
| Knowledge retrieval | [HotpotQA](hotpotqa/data/) | [gemini.sh](hotpotqa/gemini.sh) | [Score](hotpotqa/calculate_score.py) |
| Knowledge retrieval | [MMLU-Pro](mmlu-pro/data/) | [gemini.sh](mmlu-pro/gemini.sh) | [Score](mmlu-pro/calculate_score.py) |
| Knowledge retrieval | [SciFIBench](scifibench/data/) | [gemini.sh](scifibench/gemini.sh) | [Score](scifibench/calculate_score.py) |

### Use the bundled inputs

Each benchmark launcher reads `tasks/<benchmark>/data/data.json` and resolves images relative to that file. The Git checkout and source distribution include all 12 inputs and 1,440 images. The Python wheel contains the framework, experiment runners and scorers. Use the checkout for the paper runs.

The files preserve the row order, IDs, prompts and image paths from the BusMA research branch `recall-true` at `8666e866`, including the original HotpotQA and Omni-MATH formatting. AlgoPuzzleVQA row 285 uses the matching `colour_hue_0015.jpg` recovered from the same research repository at `a8bb722b`. [Dataset credits and terms](../THIRD_PARTY_NOTICES.md#benchmark-data)

GPQA follows its authors' distribution convention. The batch launcher unpacks the local password-protected archive on first use. For a single question, unpack it with the command below. [GPQA archive](gpqa/data/data.zip) · [Authors' distribution notes](https://github.com/idavidrein/gpqa#dataset-download)

```bash
python -m tasks.prepare_data gpqa
```

### Run and score

```bash
# Run one item with the benchmark solver
python -m tasks.run_benchmark --task gpqa --data_file tasks/gpqa/data/data.json --index 100 --original-tools

# Run the full batch and score it
THREADS=1 RUN_LABEL=my-gpqa-run bash tasks/gpqa/gemini.sh

# Score the saved predictions again
python tasks/gpqa/calculate_score.py --data_file tasks/gpqa/data/data.json \
    --result_dir tasks/gpqa/results/my-gpqa-run --response_type direct_output
```

**Sample selection.** The default zero-based indices are **100–299** for eleven benchmarks and **90–289** for PuzzleVQA, both inclusive. These are the 200 valid rows covered by the original launchers on the original input files. Several old shell loops also requested the first index past the end of a file. For a short check on your own data, set `FIRST_INDEX=0 LAST_INDEX=0 THREADS=1`.

**Models.** For a text-only backbone, the Chair receives the image path and the vision worker sends the pixels to a separate model. To exercise this configuration, replace the three example IDs below with IDs served by your endpoint. The judge is used only for tasks with model-based scoring and must support structured outputs.

```bash
BUSMA_MODEL=your-text-model-id BUSMA_TEXT_ONLY_CHAIR=1 BUSMA_VISION_MODEL=your-vision-model-id \
BUSMA_SCORING_MODEL=your-judge-model-id BUSMA_REASONING_EFFORT=omit \
THREADS=1 RUN_LABEL=my-mathvista-run bash tasks/mathvista/Bus.sh
```

**Script provenance.** In research revision `8666e866` on `recall-true`, the five `Bus.sh` files already used the three-worker team then named `ReCall`. Its implementation now lives in `busma/teams/benchmark/`. The twelve `gemini.sh` profiles retain their historical file names, run labels, parallel job counts and timeouts. Their original target was an earlier `solve.py` with smolagents workers. This release runs those profiles with the benchmark solver and `--original-tools`. It uses the Appendix C.4 limits of ten iterations for the Chair and five for each worker. Model selection comes from the environment. [Benchmark solver](run_benchmark.py) · [Team implementation](../busma/teams/benchmark/)

**Outputs and resuming.** A batch writes `output_<index>.json` and `final_scores_direct_output.json` under `tasks/<benchmark>/results/<label>/`. The scorer reads the predictions in that directory. Use a separate `RUN_LABEL` for each model, dataset or index range. Reusing a label resumes existing predictions. Set `BUSMA_RUN_ROOT` to place new results and logs outside the checkout. Bash runs single-worker jobs directly and uses GNU Parallel when `THREADS` exceeds one.

## Table 4 · GAIA validation

Point `--data-dir` at a GAIA snapshot you have access to. The runner reads `2023/validation/metadata.jsonl` or `metadata.parquet` and the attachments in the same directory. The official terms restrict redistribution, so GAIA stays in your local checkout. If you need a snapshot, accept the terms on the official dataset page, set `HF_TOKEN` for that account, and replace `--data-dir data/gaia` with `--use-raw-dataset` to download it on the first run. [Official access and terms](https://huggingface.co/datasets/gaia-benchmark/GAIA)

The runner records each prediction with its task ID, reference answer and difficulty level. The scoring command uses the original GAIA exact-match function and reports correct counts, denominators and accuracy overall and by level. [GAIA runner](run_gaia.py) · [Scoring command](score_gaia.py) · [Answer matcher](gaia_scorer.py)

```bash
python -m tasks.run_gaia --data-dir data/gaia --set-to-run validation --concurrency 1 --original-tools --run-name paper
python -m tasks.score_gaia output/validation/paper.jsonl
```

The score covers the rows present in the file. For comparison with Table 4, check the overall denominator against 165. Reusing a run name resumes by task ID. For a single question outside the benchmark, run the DeepResearch team directly. [DeepResearch entry point](../busma/teams/deep_research/__main__.py)

```bash
python -m busma.teams.deep_research "What is shown in this image?" --image-path /path/to/image.png --original-tools
```

## Earlier entry points

After installing the checkout, existing commands can still use the following names. Both columns use the same implementation and accept the same experiment arguments. If you are updating an editable checkout that previously had top-level `ReCall/` and `bus_agents/` directories, reinstall with the command below. Strict editable mode resolves the installed compatibility modules even when old bytecode directories remain on disk.

```bash
python -m pip install -e ".[research,scoring]" --config-settings editable_mode=strict
```

| Earlier name | Current name |
| --- | --- |
| `from ReCall.main_new import solve` | `from busma.teams.benchmark import solve` |
| `python tasks/solve_new.py` | `python -m tasks.run_benchmark` |
| `python -m bus_agents.Main_deep` | `python -m busma.teams.deep_research` |
| `python -m bus_agents.Main_gaia` | `python -m tasks.run_gaia` |
