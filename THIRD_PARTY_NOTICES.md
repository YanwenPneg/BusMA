# Third-party code

The document conversion, text browser, text inspection and visual question-answering modules in `bus_agents/Agents/scripts` are adapted from the Hugging Face smolagents Open Deep Research example. The BusMA adaptations use local package imports and user-supplied model configuration. The browser uses cookies supplied by the caller. [Upstream scripts](https://github.com/huggingface/smolagents/tree/v1.22.0/examples/open_deep_research/scripts) · [Apache License 2.0](licenses/smolagents-LICENSE)

The document converter and text browser also incorporate Microsoft AutoGen code. [Upstream document converter](https://github.com/microsoft/autogen/tree/v0.4.4/python/packages/autogen-magentic-one/src/autogen_magentic_one/markdown_browser) · [Microsoft code license](licenses/autogen-LICENSE-CODE)
