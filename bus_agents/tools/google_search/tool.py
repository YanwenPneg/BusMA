import os
import requests
from typing import Any, Dict, List

from octotools.tools.base import BaseTool


class Google_Search_Tool(BaseTool):
    def __init__(self):
        super().__init__(
            tool_name="Google_Search_Tool",
            tool_description="A tool that performs Google searches based on a given text query.",
            tool_version="1.0.0",
            input_types={
                "query": "str - The search query to be used for the Google search.",
                "num_results": "int - Optional - The number of search results to return (default: 5).",
            },
            output_type="list - A list of dictionaries containing search result information.",
            demo_commands=[
                {
                    "command": 'execution = tool.execute(query="Python programming")',
                    "description": "Perform a Google search for 'Python programming' and return the default number of results."
                },
                {
                    "command": 'execution = tool.execute(query="Machine learning tutorials", num_results=5)',
                    "description": "Perform a Google search for 'Machine learning tutorials' and return 5 results."
                },
            ],
        )
        self.api_key = os.getenv("GOOGLE_API_KEY")
        self.cx = os.getenv("GOOGLE_CX")
        self.base_url = "https://www.googleapis.com/customsearch/v1"

    def google_search(self, query: str, num_results: int = 10) -> Dict[str, Any]:
        """
        Performs a Google search using the provided query.

        Parameters:
            query (str): The search query.
            num_results (int): The number of search results to return.

        Returns:
            Dict[str, Any]: The raw search results from the Google API.
        """
        params = {
            'q': query,
            'key': self.api_key,
            'cx': self.cx,
            'num': num_results
        }

        response = requests.get(self.base_url, params=params, timeout=30)
        response.raise_for_status()
        return response.json()

    def execute(self, query: str, num_results: int = 5) -> List[Dict[str, Any]]:
        """
        Executes a Google search based on the provided query.

        Parameters:
            query (str): The search query.
            num_results (int): The number of search results to return (default: 10).

        Returns:
            List[Dict[str, Any]]: A list of dictionaries containing search result information.
        """
        if not self.api_key or not self.cx:
            return [{"error": "Set GOOGLE_API_KEY and GOOGLE_CX for Google Custom Search."}]

        try:
            results = self.google_search(query, num_results)

            if 'items' in results:
                return [
                    {
                        "title": item['title'],
                        "link": item['link'],
                        "snippet": item['snippet']
                    }
                    for item in results['items']
                ]
            else:
                return [{"error": "No results found."}]
        except requests.RequestException:
            return [{"error": "Google Search request failed"}]
        except (KeyError, ValueError) as e:
            return [{"error": f"An error occurred: {str(e)}"}]
