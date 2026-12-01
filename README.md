# Development of a Named Entity Recognition (NER) Prototype Using a Fine-Tuned Transformer Model and Gradio Framework
## NAME : KAYUM AASIF S
## REG NO : 212225230136

## AIM
To design and develop a prototype application for Named Entity Recognition (NER) by leveraging a fine-tuned Transformer model and deploying the application using the Gradio framework for user interaction and evaluation.

## PROBLEM STATEMENT
Identifying important information such as names of people, organizations, and locations from large amounts of unstructured text manually is time-consuming and inefficient. Therefore, an automated system is required to recognize and classify named entities from text using Natural Language Processing (NLP) techniques. This experiment aims to develop an interactive NER application using a fine-tuned BERT model through the Hugging Face API and deploy it using Gradio.

## DESIGN STEPS

### STEP 1: Import Libraries and Configure API
Import the required Python libraries such as Gradio, Requests, OS, and JSON. Load the Hugging Face API key and configure the API endpoint to access the pretrained NER model.

### STEP 2: Implement Named Entity Recognition
Define a function to send the input text to the Hugging Face Inference API. Process the returned response to identify and classify named entities such as persons, organizations, and locations. Merge subword tokens where necessary to obtain complete entity names.

### STEP 3: Develop and Deploy the Gradio Interface
Create an interactive Gradio interface using `gr.Interface()`. Configure a textbox to accept user input and a highlighted text component to display the recognized entities. Launch the application for user interaction and evaluation.

## PROGRAM

```
import os
import gradio as gr
from dotenv import load_dotenv
from text_generation import Client

load_dotenv()

API_KEY = os.getenv("HF_API_KEY")
API_URL = os.getenv("HF_API_FALCOM_BASE")

client = Client(
    API_URL,
    headers={"Authorization": f"Basic {API_KEY}"},
    timeout=120
)

def chatbot(message, history):
    prompt = ""

    for user, assistant in history:
        prompt += f"\nUser: {user}\nAssistant: {assistant}"

    prompt += f"\nUser: {message}\nAssistant:"

    response = client.generate(
        prompt,
        max_new_tokens=256
    )

    return response.generated_text.strip()

demo = gr.ChatInterface(
    fn=chatbot,
    title="KAYUM AASIF S - AI Chatbot",
    description="Register Number: 212225230136"
)

demo.launch(share=True)
```

## OUTPUT
<img width="1917" height="1078" alt="image" src="https://github.com/user-attachments/assets/3075d81c-87a0-4c50-a228-fb098c926b07" />
<img width="1912" height="1078" alt="image" src="https://github.com/user-attachments/assets/8973b7eb-0d42-404a-8075-21e8c094b1c1" />

## RESULT

Thus, a prototype Named Entity Recognition application was developed successfully using the Hugging Face `dslim/bert-base-NER` model and Gradio framework. The application identifies and classifies named entities from user-provided text and presents the results through an interactive interface.
