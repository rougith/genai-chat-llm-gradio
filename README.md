## Development and Deployment of a 'Chat with LLM' Application Using the Gradio Blocks Framework
# Name: Rougith D
# Reg NO: 212225220087
### AIM:
To design and deploy a "Chat with LLM" application by leveraging the Gradio Blocks UI framework to create an interactive interface for seamless user interaction with a large language model.

### PROBLEM STATEMENT:
Develop and deploy a “Chat with LLM” application using the Gradio Blocks framework that allows users to enter prompts and receive responses from a Large Language Model (LLM) through an interactive and user-friendly interface.

### DESIGN STEPS:

#### STEP 1: Create the Interface:
Use Gradio Blocks to create a chatbot, prompt textbox, system message, temperature slider, Submit, and Clear buttons.

#### STEP 2: Connect the LLM: 
Connect the respond() function to the chatbot so user prompts are processed by the LLM and responses are displayed.

#### STEP 3: Deploy the Application:
Launch the Gradio application using demo.queue().launch(share=True) and test the chatbot with different prompts.

### PROGRAM:
```
import os
import io
import IPython.display
from PIL import Image
import base64 
import requests 
requests.adapters.DEFAULT_TIMEOUT = 60

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
hf_api_key = os.environ['HF_API_KEY']
# Helper function
import requests, json
from text_generation import Client

#FalcomLM-instruct endpoint on the text_generation library
client = Client(os.environ['HF_API_FALCOM_BASE'], headers={"Authorization": f"Basic {hf_api_key}"}, timeout=120)
import gradio as gr
def format_chat_prompt(message, chat_history, instruction):
    prompt = f"System:{instruction}"
    for turn in chat_history:
        user_message, bot_message = turn
        prompt = f"{prompt}\nUser: {user_message}\nAssistant: {bot_message}"
    prompt = f"{prompt}\nUser: {message}\nAssistant:"
    return prompt
def respond(message, chat_history, instruction, temperature=0.7):
    prompt = format_chat_prompt(message, chat_history, instruction)
    chat_history = chat_history + [[message, ""]]
    stream = client.generate_stream(prompt,
                                      max_new_tokens=1024,
                                      stop_sequences=["\nUser:", "<|endoftext|>"],
                                      temperature=temperature)
                                      #stop_sequences to not generate the user answer
    acc_text = ""
    #Streaming the tokens
    for idx, response in enumerate(stream):
            text_token = response.token.text

            if response.details:
                return

            if idx == 0 and text_token.startswith(" "):
                text_token = text_token[1:]

            acc_text += text_token
            last_turn = list(chat_history.pop(-1))
            last_turn[-1] += acc_text
            chat_history = chat_history + [last_turn]
            yield "", chat_history
            acc_text = ""
with gr.Blocks() as demo:
    chatbot = gr.Chatbot(height=240)
    msg = gr.Textbox(label="Prompt")

    with gr.Accordion(label="Advanced options", open=False):
        system = gr.Textbox(
            label="System message",
            lines=2,
            value="A conversation between a user and an LLM-based AI assistant. "
                  "The assistant gives helpful and honest answers."
        )

        temperature = gr.Slider(
            label="temperature",
            minimum=0.1,
            maximum=1,
            value=0.7,
            step=0.1
        )

    btn = gr.Button("Submit")

    clear = gr.ClearButton(
        components=[msg, chatbot],
        value="Clear console"
    )

    btn.click(
        respond,
        inputs=[msg, chatbot, system],
        outputs=[msg, chatbot]
    )

    msg.submit(
        respond,
        inputs=[msg, chatbot, system],
        outputs=[msg, chatbot]
    )

gr.close_all()

demo.queue().launch(
    share=True,
    server_port=7864
)
gr.close_all()
```
### OUTPUT:
<img width="923" height="338" alt="{EBAE52F8-CAB3-4DBA-B651-65DBED9B2709}" src="https://github.com/user-attachments/assets/6d6cf704-0beb-47ee-9de5-7827ba1f0add" />




### RESULT:
The Chat with LLM application was successfully developed and deployed using the Gradio Blocks framework, allowing users to interact with the LLM through a simple web interface.
