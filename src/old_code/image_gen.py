from old_code.msgs import Messages
from old_code.utils import chat_w_llm
chat = Messages(session="test_session")
chat.new_message(chat_w_llm("Hello, how are you?", chat), role='assistant')
chat.new_message(chat_w_llm("Can you generate an image of a sunset over a mountain?", chat), role='assistant')
print(chat.messages)