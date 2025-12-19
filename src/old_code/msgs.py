import logging


logger = logging.getLogger(__name__)
ROLES = ['user', 'assistant', 'system']
class Messages:
  def __init__(self, session=None):  
    self.messages = []
    self.session_name = session.replace(' ','_')
    self.msg_count = len(self.messages)
  
  def new_message(self, message:str, role='user'):
    # method adds new message to ongoing list 
    if role not in ROLES:
      logger.error(f'you selected an incorect role: {role} please choose from: {ROLES} default is user')
      return
    
    self.messages.append({'role':role, 'content': message})
    # set session name in case i want to use in a different way later
    if self.session_name is None and (self.counter == 1 or role == 'system'):
      self.session_name = message['content'].replace(' ','_')[0:9]
  
  # def start_session(self, session_name=None, sys_prompt=None):
  #   self.session_name = session_name
  #   usr = ''
    
  #   while usr != 'exit()':
  #     usr = input("You: ")
  #     if usr == 'exit()':
  #       return

  #     if sys_prompt is not None:
  #       self.new_message(usr, ROLES[2])
  #       sys_prompt = None # set this back to None so we dont keep triggering sys instuctions
  #     else:
  #       self.new_message(usr)
      
  #     # send to llm 
  #     response =  chat_w_llm(self.messages)
  #     print('Assistant: \n')
  #     full_response = ''
  #     for chunk in response:
  #       content = chunk['message']['content']
  #       print(content, end=' ', flush=True)
  #       full_response+=content
  #     self.new_message(full_response, ROLES[1])
    
    
  #   print(self.messages) # for testing 
    