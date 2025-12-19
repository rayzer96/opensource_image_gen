import os
import base64
import json
import torch
from io import BytesIO
from typing import Dict, Any

import gradio as gr
import openai
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from dotenv import load_dotenv
load_dotenv()
from huggingface_hub import login

HF_TOKEN = os.environ.get("HF_TOKEN")

OLLAMA_BASE_URL = "http://localhost:11434/v1"

ollama = openai.OpenAI(base_url=OLLAMA_BASE_URL, api_key='ollama')
# ---- Stable Diffusion -----------------------------------------\

login(HF_TOKEN)
SD_MODEL_ID = "stabilityai/sdxl-turbo"
print("Loading Stable Diffusion …")
sd_pipe = StableDiffusionPipeline.from_pretrained(
    SD_MODEL_ID,
    torch_dtype=torch.float16,
    safety_checker=None,    # for demo – enable if you want safety filtering
)
sd_pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    sd_pipe.scheduler.config
)
sd_pipe = sd_pipe.to("cuda" if torch.cuda.is_available() else "cpu")
sd_pipe.enable_attention_slicing()  # saves VRAM

#define a tool function for the LLM to call
IMAGE_FUNC = {
    "type": "function",
    "name": "generate_image",
    "description": (
        "Generate an image with Stable Diffusion from a text prompt."
        " Returns the image encoded as a base64 PNG string."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": "The text prompt to turn into an image.",
            },
            "steps": {"type": "integer", "default": 50},
            "guidance_scale": {"type": "number", "default": 7.5},
            "width": {"type": "integer", "default": 512},
            "height": {"type": "integer", "default": 512},
        },
        "required": ["prompt"],
    },
}

def generate_image(**kwargs) -> Dict[str, Any]:
    """
    Called by the agent when it decides to invoke the image generation tool.

    Returns a dict with a single key 'image' whose value is a base64 PNG.
    """
    prompt = kwargs["prompt"]
    steps = kwargs.get("steps", 50)
    guidance_scale = kwargs.get("guidance_scale", 7.5)
    width = kwargs.get("width", 512)
    height = kwargs.get("height", 512)

    print(f"[Tool] Generating image: {prompt} (steps={steps}, scale={guidance_scale})")

    with torch.autocast("cuda" if torch.cuda.is_available() else "cpu"):
        image = sd_pipe(
            prompt=prompt,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            width=width,
            height=height,
        ).images[0]

    # Encode as PNG base64
    buf = BytesIO()
    image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return {"image": b64}

def run_chat(user_input:str) -> str:
    # build initial conversation
    messages = [
        {"role": "system", "content": "You are a helpful image creation assistant. You have the ability to generate images from a tool provided"},
        {"role": "user", "content": user_input}
    ]

    while True: 
        response = ollama.chat.completions.create(
            model="gpt-oss:20b",
            messages=messages,
            tools=[IMAGE_FUNC],
            tool_choice="auto"
        )

        assistant_msg = response.choices[0]
        messages.append(response.choices[0].message)

        if assistant_msg.finish_reason == "tool_calls":
            print("[Agent] Tool call detected", assistant_msg)
            for call in assistant_msg.message.tool_calls:
                tool_name = call.function.name
                arguments = json.loads(call.function.arguments)
                print(f"[Agent] Calling tool: {tool_name} with args: {arguments}")

                # Execute the tool
                if tool_name == "generate_image":
                    tool_response = generate_image(**arguments)
                else:
                    tool_response = {"error": f"Unknown tool {tool_name}"}

                # Send the tool's output back to the model
                tool_msg = {
                    "role": "tool",
                    "name": tool_name,
                    "content": json.dumps(tool_response),
                }
                messages.append(tool_msg)

                # Ask the model for the final answer
                continue  # go back to the top of the loop

        # 4️⃣  If no tool calls, we’re done
        else:
            # The assistant's message content is plain text.
            # If an image was generated, it will be in the assistant's content as a base64 string
            final_text = assistant_msg.message.content
            # The content may contain a base64 block that we need to extract.
            # For simplicity we’ll just return the content as-is and let the Gradio UI
            # handle the decoding if it sees a base64 PNG string.
            return final_text
        

def gradio_handler(user_prompt: str) -> tuple[str, Any]:
   
    response_text = run_chat(user_prompt)

    # The response_text may be just text, or a JSON blob with a base64 image.
    # We try to parse it; if it fails, we just show the raw text.
    try:
        data = json.loads(response_text)
        # Expect data to be {"image": "<base64>"} or {"image": "<base64>", "info": "..."}
        if "image" in data:
            b64 = data["image"]
            # Gradio can accept a base64 PNG string directly
            return data.get("info", ""), f"data:image/png;base64,{b64}"
    except json.JSONDecodeError:
        pass

    # No image – just plain text
    return response_text, None


demo = gr.Blocks()

with demo:
    gr.Markdown(
        """
# OpenAI Agent: GPT + Tool‑Calling + Stable Diffusion

*Type a creative prompt, let the LLM decide how to act, and see the generated image instantly.*
        """
    )

    with gr.Row():
        prompt = gr.Textbox(
            label="Your Prompt",
            placeholder="e.g. A futuristic city at dusk",
            lines=3,
        )
        submit = gr.Button("Generate", variant="primary")

    with gr.Row():
        assistant_text = gr.Textbox(label="Assistant Response", interactive=False)
        assistant_image = gr.Image(label="Generated Image", type="pil")

    submit.click(
        fn=gradio_handler,
        inputs=[prompt],
        outputs=[assistant_text, assistant_image],
    )

# Run the app
demo.queue().launch(css="label{font-weight:bold;margin-top:1rem}")