import base64
import json
import image_gen_app


response, messages = image_gen_app.run_chat("generate an image of a cowboy riding a robot horse through city streets, cyberpunk style")
print(messages)

for message in messages:
    if message["role"] == 'tool':
        #print(message)
        with open('generated_image.png', 'wb') as f:
            f.write(base64.b64decode(json.loads(message['content'])['image']))
        messages.pop(messages.index(message))
    print(f"{message['role']}: {message['content']}")


