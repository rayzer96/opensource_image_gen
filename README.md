# Work in Progress

# opensource_image_gen
place to share my learnings on making an opensource image generator assistant

inspiration for this project was taken from Ed Donner and his 8 week LLM Engineering course on Udemy

purpose of this is to explore generating images with stable diffusion models and do so on my local hardware 

Personally I am running this on my windows 11 machine with a nvidia gpu with around 24 GB of VRAM but his can be run with a smaller GPU around 15GB of Vram - if hardware is a problem consider changing the diffusion model. 

for simplicity I used a conda Environment but the same can be achieved with standard pip or UV 

## Instructions

- Clone this repo 
- set up Environment:
    `conda env create -f environment.yml`
    or
    `pip install -r requirements.txt`
    requirements can be found in the environment.yml
    - I use conda because sometimes getting pytorch with cuda drivers can be difficult but conda install pytorch will use your system specs to grab a cuda version if capable 
- Download ollama from ollama and pull a model you feel comfortable with running on your hardware
- If you dont already have a HuggingFace account:
    Make one [here](https://huggingface.co/)
    Create an api token
        click on your account icon in the top right
        go to "Access Tokens"
        make a access token with "Write" access
            *you can select fine-grained or just read*
- create a ".env" file and add your api token from the previous step as "HF_TOKEN" 
- optionally overide your HF_HOME environment variable to force the models to pull to a specified drive location (image_gen_app.py imports section). You will need to override the HF_HOME var before doing any imports from huggingface or it will install to the default location.
    - i noticed there is a way faster runtime not using gradio (im not a gradio pro so there may be enhancements to be made)
    - running as Admin helps if using gradio (barely)


### Common Errors / behavior

- i have set tool_choice to 'auto' when calling the chat completions api and because of that the LLM doesnt always know to use the tool since it doesnt natively support image generation (im using gpt-oss:20b for this)
- the LLM doesn't always call the function with all the required args and since i want the prompt for the image to come from the llm i dont want to have a default (probably a better way to do this) and thus a common error is missing 'prompt' arg
- some wierd behavior sometimes occurs and the model will reply to the image, sometimes its music reccomendations or a description of the image and sometimes its totally unrelated but still really fun to mess around with the output
- Gradio ui is rough and it is not yet in a usable state 