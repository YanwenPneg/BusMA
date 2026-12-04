import os
import logging
from typing import Optional
from google import genai
from google.genai import types

from functools import lru_cache


@lru_cache(maxsize=1)
def get_client():
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options=types.HttpOptions(timeout=60000))

def concatenate_messages(messages: list) -> str:
    role_mapping = {
        "system": "系统",
        "user": "用户",
        "assistant": "助手"
    }
    concatenated = ""
    for message in messages:
        role = role_mapping.get(message.get("role", ""), message.get("role", ""))
        concatenated += f"{role}: {message.get('content', '')}\n"
    return concatenated.strip()

def query_llm_gemini(sys_prompt: str,
                     user_prompt: str,
                     model: str = "gemini-2.5-flash",
                     image_path: Optional[str] = None,
                     thinking_budget: int = 1024) -> str:
    try:
        # 构造消息列表并拼接
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt}
        ]
        prompt = concatenate_messages(messages)
        
        # 配置生成参数 - 使用新的配置方式
        config = types.GenerateContentConfig(
            response_mime_type='application/json',
            temperature=1,
            thinking_config=types.ThinkingConfig(thinking_budget=thinking_budget)
            # thinking_budget=1024 默认值
            # thinking_budget=0 关闭推理
            # thinking_budget=-1 动态推理
        )
        
        # 检查是否提供了图像路径
        if image_path and os.path.exists(image_path):
            # 如果提供了图像路径，上传图像文件
            try:
                uploaded_file = get_client().files.upload(file=image_path)
                
                # 使用上传的文件和文本提示调用模型
                response = get_client().models.generate_content(
                    model=model,
                    contents=[uploaded_file, prompt],
                    config=config
                )
            except Exception as e:
                print(f"图像处理出错: {e}")
                # 如果图像处理失败，退回到纯文本模式
                response = get_client().models.generate_content(
                    model=model,
                    contents=prompt,
                    config=config
                )
        else:
            # 仅文本调用
            response = get_client().models.generate_content(
                model=model,
                contents=prompt,
                config=config
            )
        
        content = response.text.strip()
        return content
    except Exception as e:
        return f"调用 Gemini LLM 出错: {e}"
