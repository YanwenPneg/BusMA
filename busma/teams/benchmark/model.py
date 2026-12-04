import ast
import json
import os
import re
from typing import Any, Dict

from busma.model import chat_json, experiment_model


def parse_llm_response(content: str) -> Dict[str, Any]:
    """
    智能解析 LLM 返回的内容，尝试多种方法提取 JSON。
    """
    if not content:
        return {"error": "Empty response from LLM"}
    
    # Method 1: Direct JSON parse
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass
    
    # Method 2: Try to find and extract JSON block
    # Look for content between first { and last }
    start = content.find('{')
    end = content.rfind('}')
    if start != -1 and end != -1 and end > start:
        json_str = content[start:end+1]
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass
    
    # Method 3: Try Python literal eval (handles single quotes and Python format)
    try:
        # First try to find a dict-like structure
        if '{' in content and '}' in content:
            # Extract the potential dict string
            start = content.find('{')
            end = content.rfind('}')
            dict_str = content[start:end+1]
            
            # Try to parse as Python literal
            obj = ast.literal_eval(dict_str)
            if isinstance(obj, dict):
                return obj
    except:
        pass
    
    # Method 4: Fix common JSON issues and retry
    try:
        # Remove any markdown code blocks
        cleaned = re.sub(r'```[a-zA-Z]*\n?', '', content)
        cleaned = cleaned.replace('```', '')
        
        # Fix escaped quotes
        cleaned = cleaned.replace("\\'", "'")
        
        # Find JSON block again
        start = cleaned.find('{')
        end = cleaned.rfind('}')
        if start != -1 and end != -1:
            json_str = cleaned[start:end+1]
            
            # Try to parse
            try:
                return json.loads(json_str)
            except:
                # Try with Python eval as last resort
                try:
                    obj = ast.literal_eval(json_str)
                    if isinstance(obj, dict):
                        return obj
                except:
                    pass
    except:
        pass
    
    # Method 5: If all parsing fails, try to extract key fields with regex
    result = {}
    
    # Look for common fields
    patterns = {
        'receiver': r'"receiver"\s*:\s*"([^"]+)"',
        'calling': r'"calling"\s*:\s*"([^"]+)"',
        'action': r'"action"\s*:\s*"([^"]+)"',
        'communication_type': r'"communication_type"\s*:\s*"([^"]+)"',
        'message': r'"message"\s*:\s*"([^"]+)"',
        'final_answer': r'"final_answer"\s*:\s*"([^"]+)"',
        'tool': r'"tool"\s*:\s*"([^"]+)"'
    }
    
    for field, pattern in patterns.items():
        match = re.search(pattern, content)
        if match:
            result[field] = match.group(1)
    
    # If we found some fields, return them
    if result:
        # Normalize calling -> receiver
        if 'calling' in result and 'receiver' not in result:
            result['receiver'] = result.pop('calling')
        return result
    
    # Last resort: return as raw_text for debugging
    # But only if we really can't parse anything
    return {"raw_text": content, "parse_error": "Could not parse as JSON"}

def query_worker(sys_prompt, user_prompt, model=None, image_path=None, debug=False):
    """Keep the ReCall worker's tolerant parser and historical model identifier."""
    try:
        content = chat_json(sys_prompt, user_prompt, model=model or experiment_model("gemini-2.0-flash"), image_path=image_path, combined_prompt=True)
        if debug:
            print(f"[DEBUG] Raw LLM response: {content[:200]}")
        return parse_llm_response(content)
    except Exception as exc:
        return {"error": str(exc)}


def query_chair(sys_prompt, user_prompt, model=None, image_path=None,
                     thinking_budget=1024):
    # The experiment's 1024-token setting is represented by low reasoning effort.
    effort = "low" if thinking_budget > 0 else None
    # The text-only backbone sees the path in its prompt and delegates visual QA.
    if os.getenv("BUSMA_TEXT_ONLY_CHAIR") == "1":
        image_path = None
    try:
        return chat_json(sys_prompt, user_prompt, model=model or experiment_model("gemini-2.5-flash"), image_path=image_path,
                         combined_prompt=True, reasoning_effort=effort)
    except Exception as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False)
