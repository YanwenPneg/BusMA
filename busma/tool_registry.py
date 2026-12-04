import json
from typing import Any, Dict, List, Optional


class Tool:
    """Tool base class, defines the tool interface"""

    def __init__(self, name: str, description: str, parameters: Dict[str, Any]):
        self.name = name
        self.description = description
        self.parameters = parameters

    def execute(self, parameters: Dict[str, Any]) -> str:
        """Execute tool logic, to be implemented by subclasses"""
        raise NotImplementedError("Tool subclasses must implement execute method")


class ToolRegistry:
    """Tool registry, manages all available tools"""

    def __init__(self):
        self.tools = {}

    def register_tool(self, tool) -> None:
        """
        Register a tool - supports both native Tool objects and octotools BaseTool objects
        """
        # Check if it's an octotools BaseTool
        if hasattr(tool, 'get_metadata') and callable(getattr(tool, 'get_metadata')):
            # It's an octotools BaseTool
            metadata = tool.get_metadata()
            tool_name = metadata['tool_name']
            self.tools[tool_name] = tool
        else:
            # It's a native Tool
            self.tools[tool.name] = tool

    def get_tool(self, name: str) -> Optional[Any]:
        """Get a tool by name"""
        return self.tools.get(name)

    def get_tool_descriptions(self) -> List[Dict[str, Any]]:
        """Get descriptions of all tools for constructing system prompt"""
        descriptions = []

        for tool in self.tools.values():
            # Check if it's an octotools BaseTool
            if hasattr(tool, 'get_metadata') and callable(getattr(tool, 'get_metadata')):
                # It's an octotools BaseTool
                metadata = tool.get_metadata()
                input_types = metadata.get('input_types') or {}

                # Convert octotools input_types to parameters format
                parameters = {}
                for param_name, param_desc in input_types.items():
                    # Default values
                    param_type = "string"
                    required = True

                    # Extract type from description if possible
                    if " - " in param_desc:
                        type_str = param_desc.split(" - ")[0].strip().lower()
                        if "int" in type_str:
                            param_type = "integer"
                        elif "float" in type_str or "number" in type_str:
                            param_type = "number"
                        elif "bool" in type_str:
                            param_type = "boolean"

                    # Check if parameter is optional
                    if "optional" in param_desc.lower():
                        required = False

                    parameters[param_name] = {
                        "type": param_type,
                        "description": param_desc,
                        "required": required
                    }

                descriptions.append({
                    "name": metadata['tool_name'],
                    "description": metadata.get('tool_description', ''),
                    "parameters": parameters
                })
            else:
                # It's a native Tool
                descriptions.append({
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters
                })

        return descriptions

    def execute_tool(self, tool_name: str, parameters: Dict[str, Any]) -> str:
        """Execute a specific tool"""
        tool = self.get_tool(tool_name)
        if not tool:
            return f"Error: Tool '{tool_name}' not found"

        try:
            # Check if it's an octotools BaseTool
            if hasattr(tool, 'get_metadata') and callable(getattr(tool, 'get_metadata')):
                # Call the execute method with unpacked parameters
                result = tool.execute(**parameters)

                # Format result if needed
                if isinstance(result, (list, dict)):
                    return json.dumps(result, ensure_ascii=False, indent=2)
                return str(result)
            else:
                # It's a native Tool
                return tool.execute(parameters)
        except Exception as e:
            return f"Error executing tool '{tool_name}': {str(e)}"
