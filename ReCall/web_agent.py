from pathlib import Path
"""
Web Agent - Specialized in web search and information retrieval
- Google Custom Search JSON API for real-time web search
- Wikipedia library for encyclopedic summaries (hardcoded max_length=2000)
"""

import os
import asyncio
import json
from typing import Dict, Any, List, Optional

import requests
import urllib.parse
import urllib.request
import wikipedia

from .base_agent import BaseReCallAgent


class WebAgent(BaseReCallAgent):
    role = 'web'
    description = 'Web browsing, searching, gathering factual information from reliable sources, answering knowledge-based questions, researching topics\n  - He can search from wiki and google, ask for him if you do not know'
    """Agent specialized in web search and information gathering"""

    def __init__(self, name: str = "WebAgent"):
        # Register tools to BaseReCallAgent
        tools = {
            "google_search": self.google_search_tool,
            "wiki_search": self.wiki_search_tool
        }

        super().__init__(
            name=name,
            prompt_file=str(Path(__file__).resolve().parent / "web_agent_prompt.txt"),
            tools=tools,
            max_iterations=5,
            use_memory=True
        )

        # --- Google CSE Config ---
        # Prefer environment variables to avoid leaking secrets in code
        # self.cx: Optional[str] = os.getenv("GOOGLE_CX") or None
        # self.google_base_url = "https://www.googleapis.com/customsearch/v1"

        self.api_key = os.getenv("GOOGLE_API_KEY")
        self.cx = os.getenv("GOOGLE_CX") 

        self.google_base_url = "https://www.googleapis.com/customsearch/v1"

        # --- Wikipedia Config (hardcoded behavior) ---
        # Keep the same effect as your example: hardcode max_length=2000
        self.wiki_max_length: int = 2000
        # Explicitly use English
        wikipedia.set_lang("en")

        # Histories
        self.search_history: List[Dict[str, Any]] = []

    # ---------------------------------------------------------------------
    # Google Custom Search (Real-time)
    # ---------------------------------------------------------------------
    async def google_search_tool(self, query: str, num_results: int = 5) -> Dict[str, Any]:
        """
        Real Google search using Custom Search JSON API.
        Returns unified structure:
          success: {status:"success", query, num_results, results:[{title, snippet, url}]}
          error:   {status:"error", error, query}
        """
        if not self.api_key or not self.cx:
            return {
                "status": "error",
                "error": "Google API key or CX is not set. Please set GOOGLE_API_KEY and GOOGLE_CX.",
                "query": query
            }

        # Google API allows 1..10 per request
        try:
            num = int(num_results or 5)
        except Exception:
            num = 5
        num = max(1, min(num, 10))

        params = {
            "q": query,
            "key": self.api_key,
            "cx": self.cx,
            "num": num,
        }

        try:
            # requests is blocking; run in a thread to keep async flow
            resp = await asyncio.to_thread(requests.get, self.google_base_url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()

            items = data.get("items", [])
            results = [
                {
                    "title": it.get("title", ""),
                    "snippet": it.get("snippet", ""),
                    "url": it.get("link", "")
                }
                for it in items
            ]

            result = {
                "status": "success",
                "query": query,
                "num_results": len(results),
                "results": results
            }

            self.search_history.append({
                "tool": "google_search",
                "query": query,
                "results_count": len(results)
            })
            return result

        except requests.exceptions.HTTPError as e:
            # Try to expose API's error payload for easier debugging (quota/auth/etc.)
            try:
                err_payload = resp.json()
            except Exception:
                err_payload = {"message": str(e)}
            return {
                "status": "error",
                "error": f"HTTPError: {err_payload}",
                "query": query
            }
        except Exception as e:
            return {
                "status": "error",
                "error": f"Google search failed: {str(e)}",
                "query": query
            }

    # ---------------------------------------------------------------------
    # Wikipedia (same effect & formatting as your example; hardcoded params)
    # ---------------------------------------------------------------------
    def _wiki_search_blocking(self, query: str, max_length: int) -> Dict[str, Any]:
        """
        Blocking version that reproduces your example's behavior exactly and
        returns: {"output": formatted_output}
        """
        try:
            search_results = wikipedia.search(query)
            if not search_results:
                formatted_output = (
                    f"Search results for '{query}':\n\n"
                    f"Extracted text:\nNo results found for the given query."
                )
                return {"output": formatted_output}

            page = wikipedia.page(search_results[0])
            text = page.content

            if max_length != -1:
                text = text[:max_length]

            formatted_output = f"Search results for '{query}':\n"
            formatted_output += "\n".join(f"{i}. {result}" for i, result in enumerate(search_results, 1))
            formatted_output += f"\n\nExtracted text:\n{text}"
            return {"output": formatted_output}

        except wikipedia.exceptions.DisambiguationError as e:
            formatted_output = (
                f"Search results for '{query}':\n"
                + "\n".join(f"{i}. {opt}" for i, opt in enumerate(e.options, 1))
                + f"\n\nExtracted text:\nDisambiguationError: {str(e)}"
            )
            return {"output": formatted_output}

        except wikipedia.exceptions.PageError:
            formatted_output = (
                f"Search results for '{query}':\n\n"
                f"Extracted text:\nPageError: No Wikipedia page found for '{query}'."
            )
            return {"output": formatted_output}

        except Exception as ex:
            formatted_output = (
                f"Search results for '{query}':\n\n"
                f"Extracted text:\nError searching Wikipedia: {str(ex)}"
            )
            return {"output": formatted_output}

    async def wiki_search_tool(self, query: str, sentences: int = 3) -> Dict[str, Any]:
        """
        Async wrapper with hardcoded max_length=2000 (same effect as your example).
        Returns unified structure:
          success: {status:"success", query, output}
          error:   {status:"error", query, error}
        """
        max_length = self.wiki_max_length  # hardcoded

        try:
            data = await asyncio.to_thread(self._wiki_search_blocking, query, max_length)

            # Log history (coarse)
            self.search_history.append({
                "tool": "wiki_search",
                "query": query,
                "found": True
            })

            return {
                "status": "success",
                "query": query,
                "output": data.get("output", "")
            }

        except Exception as e:
            return {
                "status": "error",
                "query": query,
                "error": f"Wikipedia search failed: {str(e)}"
            }

    # ---------------------------------------------------------------------
    # History helpers
    # ---------------------------------------------------------------------
    def get_search_history(self) -> List[Dict[str, Any]]:
        return self.search_history

    def clear_history(self):
        self.search_history = []
        self.task_memory = []
        self.tool_results = []
