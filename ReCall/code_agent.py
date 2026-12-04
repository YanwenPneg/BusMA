import sys
from pathlib import Path
"""
Code Agent - Example implementation of ReCall Agent
Specializes in code generation and execution
"""

import asyncio
import subprocess
import tempfile
import os
from typing import Dict, Any, List
from .base_agent import BaseReCallAgent


class CodeAgent(BaseReCallAgent):
    role = 'code'
    description = 'Writing and executing code, data processing, calculations, analysis, mathematical reasoning, logic puzzles\n  - Give all Math task to him, do not reason by yourself\n  - If his return a empty or wrong message, change a angle or subtask and guide him.'
    """Agent specialized in code generation and execution"""
    
    def __init__(self, name: str = "CodeAgent"):
        # Define single code executor tool
        tools = {
            "code_executor": self.code_executor_tool
        }
        
        # Initialize with code agent prompt
        super().__init__(
            name=name,
            prompt_file=str(Path(__file__).resolve().parent / "code_agent_prompt.txt"),
            tools=tools,
            max_iterations=5,  # More iterations for complex coding tasks
            use_memory=True
        )
        
        # Code execution history
        self.execution_history = []
        
    async def code_executor_tool(self, code: str, language: str = "python") -> Dict[str, Any]:
        """
        Tool for executing code
        The agent should generate new code each time and pass it to this tool
        
        Args:
            code: The code to execute
            language: Programming language (currently only supports python)
        
        Returns:
            Execution results including output and any errors
        """
        
        if language.lower() != "python":
            return {
                "status": "error",
                "error": f"Language '{language}' not supported. Only Python is supported."
            }
        
        try:
            # Create temporary file for code execution
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                f.write(code)
                temp_file = f.name
            
            # Execute the code with timeout
            result = await asyncio.to_thread(subprocess.run,
                [sys.executable, temp_file],
                capture_output=True,
                text=True,
                timeout=10  # 10 second timeout
            )
            
            # Clean up temporary file
            os.unlink(temp_file)
            
            # Prepare execution result
            execution_result = {
                "status": "success" if result.returncode == 0 else "error",
                "stdout": result.stdout,
                "stderr": result.stderr,
                "return_code": result.returncode,
                "code": code[:500]  # Store first 500 chars of code for reference
            }
            
            # Store in history
            self.execution_history.append(execution_result)
            
            return execution_result
            
        except subprocess.TimeoutExpired:
            # Clean up file if timeout occurred
            try:
                os.unlink(temp_file)
            except:
                pass
                
            return {
                "status": "error",
                "error": "Code execution timed out after 10 seconds",
                "code": code[:500]
            }
            
        except Exception as e:
            # Clean up file if any other error occurred
            try:
                os.unlink(temp_file)
            except:
                pass
                
            return {
                "status": "error",
                "error": str(e),
                "code": code[:500]
            }
    
    def get_execution_history(self) -> List[Dict[str, Any]]:
        """Get history of code executions"""
        return self.execution_history
    
    def clear_history(self):
        """Clear execution history"""
        self.execution_history = []
        self.task_memory = []
        self.tool_results = []
