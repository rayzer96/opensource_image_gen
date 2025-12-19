import os
import base64
import json
import torch
from io import BytesIO
from typing import Dict, Any

import gradio as gr
import openai
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

# import os
# from openai import OpenAI
# from diffusers import AutoPipelineForText2Image
# import json
# import torch
from dotenv import load_dotenv
load_dotenv()
from huggingface_hub import login

from old_code.msgs import Messages
HF_TOKEN = os.environ.get("HF_TOKEN")
HF_CACHE = os.environ.get("HF_HOME")

OLLAMA_BASE_URL = "http://localhost:11434/v1"

ollama = openai.OpenAI(base_url=OLLAMA_BASE_URL, api_key='ollama')

def make_image(prompt: str) -> bytes:
    login(HF_TOKEN)
    print("PyTorch version:", torch.__version__)
    print("CUDA version embedded in PyTorch:", torch.version.cuda)
    print("CuDNN version:", torch.backends.cudnn.version())
    print("CUDA available?", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("Device count:", torch.cuda.device_count())
        for i in range(torch.cuda.device_count()):
            print(f"Device {i}: {torch.cuda.get_device_name(i)}")

    pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sdxl-turbo", torch_dtype=torch.float16, variant="fp16")
    pipe.to("cuda")
    image = pipe(prompt=prompt, num_inference_steps=4, guidance_scale=0.0).images[0]
    return image

IMAGE_FUNC = {
    "name": "make_image",
    "description": "Generate an image based on a text prompt using a local Stable Diffusion XL model.",
    "parameters": {
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": "The text prompt to generate the image from."
            }
        },
        "required": ["prompt"],
        "additionalProperties": False
    }
}


def handle_tool_call(message):
    tool_call = message.tool_calls[0]
    if tool_call.function_name == "make_image":
        arguments = json.loads(tool_call.function.arguments)
        prompt = arguments.get("prompt")
        image = make_image(prompt)
        image_path = os.path.abspath("./images/make_image.png")
        with open(image_path, "wb") as f:
            f.write(image)
    return image_path

def chat_w_llm(message: str, history: Messages, model="gpt-oss:20b", tools=None) -> str:
    if tools is None:
        tools = [IMAGE_FUNC]
    history.new_message(message, role='user')

    response = ollama.chat.completions.create(
        model=model,
        messages=history.messages,
        tools=tools
    )
    if response.choices[0].finish_reason == "tool_call":
        message = response.choices[0].message
        image_path = handle_tool_call(message)
        history.new_message(message.content, role='assistant')
    return response.choices[0].message.content
