import os
import json
import re
import ast
from typing import Optional, Any, Dict
from google import genai
from google.genai import types

# 初始化 Gemini 客户端
from functools import lru_cache


@lru_cache(maxsize=1)
def get_client():
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options=types.HttpOptions(timeout=60000))

def concatenate_messages(messages: list) -> str:
    """
    将 system 和 user 消息拼接成一个字符串。
    """
    role_mapping = {
        "system": "系统",
        "user": "用户",
        "assistant": "助手"
    }
    concatenated = ""
    for message in messages:
        role = message.get("role", "")
        role_cn = role_mapping.get(role.lower(), role)
        concatenated += f"{role_cn}: {message.get('content', '')}\n"
    return concatenated.strip()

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

def query_llm_gemini(sys_prompt: str,
                     user_prompt: str,
                     model: str = "gemini-2.0-flash",
                     image_path: Optional[str] = None,
                     debug: bool = False) -> Dict[str, Any]:
    """
    调用 Gemini API 并智能解析返回结果。
    
    Args:
        sys_prompt: 系统提示
        user_prompt: 用户提示
        model: 模型名称
        image_path: 可选的图像路径
        debug: 是否打印调试信息
    
    Returns:
        解析后的字典，如果解析失败则包含 raw_text 和 parse_error
    """
    try:
        # 拼接 prompt
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt}
        ]
        prompt = concatenate_messages(messages)
        
        # 配置生成参数
        generation_config = types.GenerateContentConfig(
            response_mime_type='application/json',
            temperature=1,
        )
        
        # 处理图像（如果有）
        if image_path and os.path.exists(image_path):
            try:
                uploaded_file = get_client().files.upload(file=image_path)
                response = get_client().models.generate_content(
                    model=model,
                    contents=[uploaded_file, prompt],
                    config=generation_config
                )
            except Exception as e:
                print(f"图像处理出错: {e}")
                response = get_client().models.generate_content(
                    model=model,
                    contents=prompt,
                    config=generation_config
                )
        else:
            response = get_client().models.generate_content(
                model=model,
                contents=prompt,
                config=generation_config
            )
        
        # 获取响应文本
        content = response.text.strip()
        
        if debug:
            print(f"[DEBUG] Raw LLM response: {content[:200]}...")
        
        # 智能解析响应
        parsed = parse_llm_response(content)
        
        if debug and "parse_error" in parsed:
            print(f"[DEBUG] Parse error: {parsed['parse_error']}")
        
        return parsed
        
    except Exception as e:
        return {"error": f"调用 Gemini LLM 出错: {e}"}
