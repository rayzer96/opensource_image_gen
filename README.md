# opensource_image_gen
place to share my learnings on making an opensource image generator assistant

inspiration for this project was taken from Ed Donner and his 8 week LLM Engineering course on Udemy

purpose of this is to explore generating images with stable diffusion models and do so on my local hardware 

Personally I am running this on my windows 11 machine with a nvidia gpu with around 24 GB of VRAM but his can be run with a smaller GPU. 

for simplicity I used a conda Environment but the same can be achieved with standard pip or UV 

## Instructions

- Clone this repo 
- set up Environment:
    `conda create -n my_env python=3.12`
    `pip install -r requirements.txt`
    Download ollama: 
- If you dont already have a HuggingFace account:
    Make one [here](https://huggingface.co/)
    Create an api token
        click on your account icon in the top right
        go to "Access Tokens"
        make a access token with "Write" access
            *you can select fine-grained or just read*
- create a ".env" file and add your api token from the previous step as "HF_TOKEN" 