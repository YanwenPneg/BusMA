import os
import base64
import openai
import logging
import json
from openai import OpenAI

from functools import lru_cache


@lru_cache(maxsize=1)
def get_client():
    return OpenAI(timeout=60.0, max_retries=0)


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


def is_model_reply(text: str) -> bool:
    try:
        parsed = json.loads(text)
        return not (isinstance(parsed, dict) and parsed.get("error"))
    except json.JSONDecodeError:
        return False


def query_llm(
    sys_prompt: str,
    user_prompt: str,
    image_path: str = None,           # ✅ 新增参数，默认不传就是纯文本
    model: str = "gemini-2.5-flash",
    temperature: float = 1,
    reasoning_effort= "low",
    max_retries: int = 3
) -> str:
    """
    调用 OpenAI ChatCompletion API 获取 LLM 的回复，支持可选图片输入，
    并确保返回为合法 JSON。
    """

    # -------- 1. 构造 messages --------
    # 情况 A：有图片且文件存在 -> 图文多模态
    if image_path and os.path.exists(image_path):
        with open(image_path, "rb") as f:
            img_bytes = f.read()
        img_b64 = base64.b64encode(img_bytes).decode("utf-8")

        # content 使用数组形式：文本 + 图片
        messages = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            # 这里假设是 png，你也可以判断后改成 image/jpeg
                            "url": f"data:image/png;base64,{img_b64}"
                        },
                    },
                ],
            },
        ]
    else:
        # 情况 B：没有图片 -> 保持原来的纯文本形式
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

    if not (image_path and os.path.exists(image_path)):
        prompt = concatenate_messages(messages) 

    last_content = ""
    for attempt in range(max_retries):
        try:
            response = get_client().chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                reasoning_effort="low",
                response_format={"type": "json_object"},
            )

            content = response.choices[0].message.content.strip()
            print(content)
            last_content = content

            # 去掉可能的 ```json 包裹
            if content.startswith("```json") and content.endswith("```"):
                content = content[7:-3].strip()
            elif content.startswith("```") and content.endswith("```"):
                content = content[3:-3].strip()

            if is_model_reply(content):
                return content
            else:
                print("JSON 解析失败，原始输出如下：")
                print(content)
                logging.warning(
                    f"Attempt {attempt+1}: Invalid JSON response:\n{content}"
                )
        except Exception as e:
            logging.error(f"Attempt {attempt+1}: Error querying LLM: {e}")

    raise RuntimeError("Model did not return valid JSON within the retry limit")
