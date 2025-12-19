import gradio as gr
from image_gen_app import gradio_handler



if __name__ == "__main__":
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