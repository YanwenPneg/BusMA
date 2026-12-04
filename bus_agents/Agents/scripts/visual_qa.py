import base64
import json
import mimetypes
import os
import uuid
from io import BytesIO

import PIL.Image
import requests
from dotenv import load_dotenv
# from huggingface_hub import InferenceClient  # <- 不再使用

from smolagents import Tool, tool



# ---- NEW: OpenAI client builder (keeps custom base_url via env) ----
def build_openai_client():
    from openai import OpenAI
    return OpenAI(timeout=60.0)

# ---- CHANGED: use OpenAI SDK instead of HF/HTTP ----
def process_images_and_text(image_path, query, client):
    mime_type, _ = mimetypes.guess_type(image_path)
    mime_type = mime_type or "image/jpeg"

    # encode local image to data URL
    image = PIL.Image.open(image_path).convert("RGB")
    buf = BytesIO()
    # 统一用 JPEG
    image.save(buf, format="JPEG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    data_url = f"data:{mime_type};base64,{b64}"

    model = os.getenv("OPENAI_VQA_MODEL", "gpt-4o")
    resp = client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": query},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }],
        max_tokens=200,  # 保持与原始参数一致
    )
    return (resp.choices[0].message.content or "").strip()


# Function to encode the image (kept)
def encode_image(image_path):
    if image_path.startswith("http"):
        user_agent = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36 Edg/119.0.0.0"
        request_kwargs = {"headers": {"User-Agent": user_agent}, "stream": True}

        response = requests.get(image_path, **request_kwargs)
        response.raise_for_status()
        content_type = response.headers.get("content-type", "")
        extension = mimetypes.guess_extension(content_type) or ".download"

        fname = str(uuid.uuid4()) + extension
        download_path = os.path.abspath(os.path.join("downloads", fname))

        os.makedirs(os.path.dirname(download_path), exist_ok=True)
        with open(download_path, "wb") as fh:
            for chunk in response.iter_content(chunk_size=512):
                fh.write(chunk)
        image_path = download_path

    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def resize_image(image_path):
    img = PIL.Image.open(image_path)
    width, height = img.size
    img = img.resize((int(width / 2), int(height / 2)))
    new_image_path = f"resized_{image_path}"
    img.save(new_image_path)
    return new_image_path


class VisualQATool(Tool):
    name = "visualizer"
    description = "A tool that can answer questions about attached images."
    inputs = {
        "image_path": {
            "description": "The path to the image on which to answer the question",
            "type": "string",
        },
        "question": {"description": "the question to answer", "type": "string", "nullable": True},
    }
    output_type = "string"

    # CHANGED: replace HF InferenceClient with OpenAI client
    def forward(self, image_path: str, question: str | None = None) -> str:
        output = ""
        add_note = False
        if not question:
            add_note = True
            question = "Please write a detailed caption for this image."
        try:
            output = process_images_and_text(image_path, question, build_openai_client())
        except Exception as e:
            print(e)
            if "Payload Too Large" in str(e):
                new_image_path = resize_image(image_path)
                output = process_images_and_text(new_image_path, question, build_openai_client())

        if add_note:
            output = f"You did not provide a particular question, so here is a detailed caption for the image: {output}"
        return output


@tool
def visualizer(image_path: str, question: str | None = None) -> str:
    """A tool that can answer questions about attached images.

    Args:
        image_path: The path to the image on which to answer the question. This should be a local path to downloaded image.
        question: The question to answer.
    """
    import mimetypes
    import os

    add_note = False
    if not question:
        add_note = True
        question = "Please write a detailed caption for this image."
    if not isinstance(image_path, str):
        raise Exception("You should provide at least `image_path` string argument to this tool!")

    mime_type, _ = mimetypes.guess_type(image_path)
    mime_type = mime_type or "image/jpeg"
    base64_image = encode_image(image_path)
    data_url = f"data:{mime_type};base64,{base64_image}"

    client = build_openai_client()
    model = 'gemini-2.5-flash'  
    resp = client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": question},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }],
        max_tokens=30000,
        # reasoning_effort="low",
    )
    output = (resp.choices[0].message.content or "").strip()

    if add_note:
        output = f"You did not provide a particular question, so here is a detailed caption for the image: {output}"
    return output
