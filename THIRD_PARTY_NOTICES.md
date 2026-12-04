# Third-party code

The architecture illustration in `assets/busma-overview.png` reproduces Figure 2 from *BusMA* by Yanwen Peng, Delvin Ce Zhang, Xi Wang and Nikolaos Aletras (2026). The figure was cropped from page 650 of the published paper. [ACL Anthology](https://aclanthology.org/2026.aacl-long.31.pdf#page=4)

The GAIA answer matcher in `bus_agents/Agents/scripts/gaia_scorer.py` is the Open Deep Research scorer used by the research repository. [Upstream scorer](https://github.com/huggingface/smolagents/blob/v1.22.0/examples/open_deep_research/scripts/gaia_scorer.py) · [Apache License 2.0](licenses/smolagents-LICENSE)

The document conversion, text browser, text inspection and visual question-answering modules in `bus_agents/Agents/scripts` are adapted from the Hugging Face smolagents Open Deep Research example. The BusMA adaptations use local package imports and user-supplied model configuration. The browser uses cookies supplied by the caller. [Upstream scripts](https://github.com/huggingface/smolagents/tree/v1.22.0/examples/open_deep_research/scripts) · [Apache License 2.0](licenses/smolagents-LICENSE)

The document converter and text browser also incorporate Microsoft AutoGen code. [Upstream document converter](https://github.com/microsoft/autogen/tree/v0.4.4/python/packages/autogen-magentic-one/src/autogen_magentic_one/markdown_browser) · [Microsoft code license](licenses/autogen-LICENSE-CODE)

The Google Custom Search, Wikipedia and image QA tools use OctoTools' BaseTool interface. These tools are adapted from the versions in the Bus research repository. BusMA retains their tool names, metadata and execution interface, reads credentials from the environment, and sends vision requests through an OpenAI-compatible endpoint. The benchmark scoring scripts are adapted from the OctoTools tasks. [OctoTools](https://github.com/octotools/octotools) · [MIT license for OctoTools code](licenses/octotools-LICENSE) · [Attribution license for OctoTools tasks](licenses/octotools-LICENSE-TASKS)
