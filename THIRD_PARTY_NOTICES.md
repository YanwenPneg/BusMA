# Third-party notices

The architecture illustration in `assets/busma-overview.png` reproduces Figure 2 from *BusMA* by Yanwen Peng, Delvin Ce Zhang, Xi Wang and Nikolaos Aletras (2026). The figure was cropped from page 650 of the published paper. [ACL Anthology](https://aclanthology.org/2026.aacl-long.31.pdf#page=4)

The GAIA answer matcher in `bus_agents/Agents/scripts/gaia_scorer.py` is the Open Deep Research scorer used by the research repository. [Upstream scorer](https://github.com/huggingface/smolagents/blob/v1.22.0/examples/open_deep_research/scripts/gaia_scorer.py) · [Apache License 2.0](licenses/smolagents-LICENSE)

The document conversion, text browser, text inspection and visual question-answering modules in `bus_agents/Agents/scripts` are adapted from the Hugging Face smolagents Open Deep Research example. The BusMA adaptations use local package imports and user-supplied model configuration. The browser uses cookies supplied by the caller. [Upstream scripts](https://github.com/huggingface/smolagents/tree/v1.22.0/examples/open_deep_research/scripts) · [Apache License 2.0](licenses/smolagents-LICENSE)

The document converter and text browser also incorporate Microsoft AutoGen code. [Upstream document converter](https://github.com/microsoft/autogen/tree/v0.4.4/python/packages/autogen-magentic-one/src/autogen_magentic_one/markdown_browser) · [Microsoft code license](licenses/autogen-LICENSE-CODE)

The Google Custom Search, Wikipedia and image QA tools use OctoTools' BaseTool interface. These tools are adapted from the versions in the Bus research repository. BusMA retains their tool names, metadata and execution interface, reads credentials from the environment, and sends vision requests through an OpenAI-compatible endpoint. The benchmark scoring scripts are adapted from the OctoTools tasks. [OctoTools](https://github.com/octotools/octotools) · [MIT license for OctoTools code](licenses/octotools-LICENSE) · [Attribution license for OctoTools tasks](licenses/octotools-LICENSE-TASKS)

## Benchmark data

The Table 3 inputs were copied from the BusMA research checkout. They preserve the research team's selections, task formatting, image paths and row order. The underlying questions, images and annotations retain their source terms. Please cite the corresponding datasets when publishing results.

| Benchmark | Original project and terms |
| --- | --- |
| AlgoPuzzleVQA and PuzzleVQA | [Declare Lab's multimodal puzzle datasets](https://github.com/declare-lab/LLM-PuzzleTest) · [MIT license](licenses/puzzletest-LICENSE) |
| CLEVR-Math | [CLEVR-Math dataset card](https://huggingface.co/datasets/dali-does/clevr-math) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Game of 24 | [Tree of Thoughts, Game of 24 data](https://github.com/princeton-nlp/tree-of-thought-llm/tree/master/data/24) · [MIT license](licenses/tree-of-thoughts-LICENSE) |
| GPQA | David Rein et al. request password-protected distribution. This release archives the BusMA-formatted questions with the authors' published password. [Distribution instructions](https://github.com/idavidrein/gpqa#dataset-download) · [Dataset card](https://huggingface.co/datasets/Idavidrein/gpqa) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Hallusion-VD | [HallusionBench, Tianrui Guan et al.](https://github.com/tianyi-lab/HallusionBench) · [BSD 3-Clause license](licenses/hallusionbench-LICENSE) |
| HotpotQA | BusMA keeps the original training order and adds a short-answer instruction and row IDs. [HotpotQA, Zhilin Yang et al.](https://hotpotqa.github.io/) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| MathVista | Pan Lu et al. license the new benchmark contributions under CC BY-SA 4.0. Original images and questions retain their authors' rights. The dataset terms permit commercial testing and prohibit training use. [MathVista terms and source attribution](https://huggingface.co/datasets/AI4Math/MathVista#license) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| MMLU-Pro | [TIGER-Lab dataset card and MIT license designation](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) |
| Omni-MATH | The BusMA input retains its original formatting of mathematical expressions. [Omni-MATH dataset card](https://huggingface.co/datasets/KbsdJames/Omni-MATH) · [Apache License 2.0](LICENSE) |
| SciFIBench | Jonathan Roberts et al. release the dataset under noncommercial, share-alike terms. [SciFIBench](https://scifibench.github.io/) · [Paper, Appendix C.1](https://papers.nips.cc/paper_files/paper/2024/file/217bb44ab14621754db8a392163e6b07-Paper-Datasets_and_Benchmarks_Track.pdf#page=17) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| VQA 2.0 | VQA Consortium annotations are CC BY 4.0. COCO images retain individual image licenses. [VQA terms](https://visualqa.org/terms.html) · [COCO terms](https://cocodataset.org/#termsofuse) |

The Table 4 runner accepts a local GAIA snapshot. GAIA's authors limit redistribution to gated or private repositories on Hugging Face. Obtain the questions and attachments through their access process. [Official GAIA dataset and terms](https://huggingface.co/datasets/gaia-benchmark/GAIA)
