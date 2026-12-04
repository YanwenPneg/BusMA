# Reproducing the BusMA experiments

> [!IMPORTANT]
> The original hosted versions of **DeepSeek-V3** and **Gemini 2.5 Flash** (backbones) and **Gemini 2.0 Flash** (vision for the DeepSeek runs) have been retired. The old Gemini 2.5 Flash API name can still return a response from a replacement model. For new runs, set `BUSMA_MODEL` to a model your endpoint currently serves and record the exact model IDs used for generation, vision and scoring. Scores can differ from the paper. [Google model lifecycle](https://ai.google.dev/gemini-api/docs/deprecations) · [DeepSeek API changes](https://api-docs.deepseek.com/updates/)

Create and activate the environment, install `.[research,scoring]`, and configure `.env` as described in the [installation guide](../README.md#installation). Run the commands below from the BusMA repository root. For a first run, the [homepage examples](../README.md#paper-and-experiments) take you from input through scoring for both experiments. The paper reports 200 items per benchmark in Table 3 and 165 GAIA validation questions in Table 4. [Published paper, §4](https://aclanthology.org/2026.aacl-long.31.pdf#page=5)

## Table 3 · Benchmark runs

| Domain | Benchmark | Run and score | Score existing predictions |
| --- | --- | --- | --- |
| Visual reasoning | AlgoPuzzleVQA | [Bus.sh](algopuzzlevqa/Bus.sh) · [gemini.sh](algopuzzlevqa/gemini.sh) | [Score](algopuzzlevqa/calculate_score.py) |
| Visual reasoning | Hallusion-VD | [gemini.sh](hallusion-vd/gemini.sh) | [Score](hallusion-vd/calculate_score.py) |
| Visual reasoning | PuzzleVQA | [gemini.sh](puzzlevqa/gemini.sh) | [Score](puzzlevqa/calculate_score.py) |
| Visual reasoning | VQA 2.0 | [gemini.sh](vqav2/gemini.sh) | [Score](vqav2/calculate_score.py) |
| Mathematical reasoning | CLEVR-Math | [Bus.sh](clevr-math/Bus.sh) · [gemini.sh](clevr-math/gemini.sh) | [Score](clevr-math/calculate_score.py) |
| Mathematical reasoning | Game of 24 | [Bus.sh](gameof24/Bus.sh) · [gemini.sh](gameof24/gemini.sh) | [Score](gameof24/calculate_score.py) |
| Mathematical reasoning | MathVista | [Bus.sh](mathvista/Bus.sh) · [gemini.sh](mathvista/gemini.sh) | [Score](mathvista/calculate_score.py) |
| Mathematical reasoning | Omni-MATH | [Bus.sh](omni-math/Bus.sh) · [gemini.sh](omni-math/gemini.sh) | [Score](omni-math/calculate_score.py) |
| Knowledge retrieval | GPQA | [gemini.sh](gpqa/gemini.sh) | [Score](gpqa/calculate_score.py) |
| Knowledge retrieval | HotpotQA | [gemini.sh](hotpotqa/gemini.sh) | [Score](hotpotqa/calculate_score.py) |
| Knowledge retrieval | MMLU-Pro | [gemini.sh](mmlu-pro/gemini.sh) | [Score](mmlu-pro/calculate_score.py) |
| Knowledge retrieval | SciFIBench | [gemini.sh](scifibench/gemini.sh) | [Score](scifibench/calculate_score.py) |

### Prepare the inputs

For ten benchmarks, use the `tasks/<benchmark>/data/` directory from the pinned OctoTools revision below. Their `data.json` files match the research checkout byte for byte. Keep any adjacent image directories. The solver resolves relative image paths against the JSON file. [OctoTools benchmark data](https://github.com/octotools/octotools/tree/c773f839fb90ce906c153dd6e80d80bbc01ad234/tasks)

```bash
# Example for a single benchmark. Add other task directories to the sparse checkout as needed.
git clone --filter=blob:none --sparse https://github.com/octotools/octotools.git octotools-data
git -C octotools-data checkout c773f839fb90ce906c153dd6e80d80bbc01ad234
git -C octotools-data sparse-checkout set tasks/gpqa/data tasks/omni-math/data
```

Two benchmarks have BusMA-specific inputs. For Omni-MATH, the research input doubles each literal dollar sign in the OctoTools question, query and answer fields. For HotpotQA, use the official training JSON in its original order. The preparation script assigns row IDs and appends the original short-answer instruction. [HotpotQA training data](https://hotpotqa.github.io/) · [Preparation script](prepare_data.py)

```bash
python -m tasks.prepare_data omni-math octotools-data/tasks/omni-math/data/data.json tasks/omni-math/data/data.json
python -m tasks.prepare_data hotpotqa /path/to/hotpot_train_v1.1.json tasks/hotpotqa/data/data.json
```

### Run and score

```bash
# Run one item with the benchmark solver
python tasks/solve_new.py --data_file /path/to/data.json --index 100 --original-tools

# Run the full batch and score it
DATA_FILE=octotools-data/tasks/gpqa/data/data.json THREADS=1 RUN_LABEL=my-gpqa-run bash tasks/gpqa/gemini.sh

# Score the saved predictions again
python tasks/gpqa/calculate_score.py --data_file octotools-data/tasks/gpqa/data/data.json \
    --result_dir tasks/gpqa/results/my-gpqa-run --response_type direct_output
```

**Sample selection.** The default zero-based indices are **100–299** for eleven benchmarks and **90–289** for PuzzleVQA, both inclusive. These are the 200 valid rows covered by the original launchers on the original input files. Several old shell loops also requested the first index past the end of a file. For a short check on your own data, set `FIRST_INDEX=0 LAST_INDEX=0 THREADS=1`.

**Models.** For a text-only backbone, the Chair receives the image path and the vision worker sends the pixels to a separate model. To exercise this configuration, replace the three example IDs below with IDs served by your endpoint. The judge is used only for tasks with model-based scoring and must support structured outputs.

```bash
BUSMA_MODEL=your-text-model-id BUSMA_TEXT_ONLY_CHAIR=1 BUSMA_VISION_MODEL=your-vision-model-id \
BUSMA_SCORING_MODEL=your-judge-model-id BUSMA_REASONING_EFFORT=omit \
DATA_FILE=/path/to/data.json THREADS=1 RUN_LABEL=my-mathvista-run bash tasks/mathvista/Bus.sh
```

**Script provenance.** In research revision `8666e866` on `recall-true`, the five `Bus.sh` files already used the ReCall three-worker solver. The twelve `gemini.sh` profiles retain their historical file names, run labels, parallel job counts and timeouts. Their original target was an earlier `solve.py` with smolagents workers. This release runs those profiles with the [ReCall solver](solve_new.py) and `--original-tools`. It uses the Appendix C.4 limits of ten iterations for the Chair and five for each worker. Model selection comes from the environment.

**Outputs and resuming.** A batch writes `output_<index>.json` and `final_scores_direct_output.json` under `tasks/<benchmark>/results/<label>/`. The scorer reads the predictions in that directory. Use a separate `RUN_LABEL` for each model, dataset or index range. Reusing a label resumes existing predictions. Set `BUSMA_RUN_ROOT` to place new results and logs outside the checkout. Bash runs single-worker jobs directly and uses GNU Parallel when `THREADS` exceeds one.

## Table 4 · GAIA validation

Give `HF_TOKEN` access to the selected GAIA dataset. The [GAIA runner](../bus_agents/Main_gaia.py) records each prediction with its task ID, reference answer and difficulty level. The [scoring command](score_gaia.py) uses the original [GAIA exact-match function](../bus_agents/Agents/scripts/gaia_scorer.py) and reports correct counts, denominators and accuracy overall and by level.

```bash
python -m bus_agents.Main_gaia --set-to-run validation --concurrency 1 --original-tools --run-name paper
python -m tasks.score_gaia output/validation/paper.jsonl
```

The score covers the rows present in the file. For comparison with Table 4, check the overall denominator against 165. Reusing a run name resumes by task ID. For a single question outside the benchmark, use the [DeepResearch entry point](../bus_agents/Main_deep.py).

```bash
python -m bus_agents.Main_deep "What is shown in this image?" --image-path /path/to/image.png --original-tools
```
