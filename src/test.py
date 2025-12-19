import image_gen_app

image = image_gen_app.generate_image(
    prompt="A futuristic city at dusk", 
    steps=50, 
    guidance_scale=7.5, 
    width=512, 
    height=512
)
print("Generated image (base64 PNG):", image['image'])