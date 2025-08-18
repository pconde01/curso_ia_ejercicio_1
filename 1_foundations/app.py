from dotenv import load_dotenv
from openai import OpenAI
import json
import os
import requests
from pypdf import PdfReader
import gradio as gr
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from tinydb import TinyDB, Query


load_dotenv(override=True)

def push(message_text):
   telegram_bot_token = os.getenv('TELEGRAM_BOT_TOKEN')
   chat_id = os.getenv('CHAT_ID')

   url = f"https://api.telegram.org/bot{telegram_bot_token}/sendMessage"
   params = {
             'chat_id': chat_id,
             'text': message_text
            }
   requests.get(url, params=params)


def preguntas_y_respuestas():
    db = TinyDB('me/db.json')
    db.insert({'pregunta': '¿Donde vivis?', 'respuesta': 'Argentina Buenos Aires, Quilmes', })
    db.insert({'pregunta': '¿Tenes algun problema en trabajar con Linix?', 'respuesta': 'No tengo experiencia con ese systema oeprativo', })
    db.insert({'pregunta': '¿te reubicarias en otro pais?', 'respuesta': 'No, tengo una familia y no me gusta la idea de mudarme', })
    preguntas_y_respuestas = db.all()
    return preguntas_y_respuestas


def record_user_details(email, name="Nombre no proporcionado", notes="no proporcionado"):
    push(f"Recorda {name} con email {email} y notas {notes}")
    return {"recorda": "ok"}

def record_unknown_question(question):
    push(f"Recorda {question}")
    return {"recorda": "ok"}

record_user_details_json = {
    "name": "record_user_details",
    "description": "Utilice esta herramienta para registrar que un usuario está interesado en estar en contacto y proporcionó una dirección de correo electrónico.",
    "parameters": {
        "type": "object",
        "properties": {
            "email": {
                "type": "string",
                "description": "La dirección de correo electrónico de esta usuario"
            },
            "name": {
                "type": "string",
                "description": "El nombre del usuario, si la proporcionaron."
            }
            ,
            "notes": {
                "type": "string",
                "description": "Cualquier información adicional sobre la conversación que valga la pena grabar para dar contexto."
            }
        },
        "required": ["email"],
        "additionalProperties": False
    }
}

record_unknown_question_json = {
    "name": "record_unknown_question",
    "description": "Utilice siempre esta herramienta para registrar cualquier pregunta que no pueda responderse porque no sabía la respuesta.",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "La pregunta que no pudo ser respondida"
            },
        },
        "required": ["question"],
        "additionalProperties": False
    }
}

tools = [{"type": "function", "function": record_user_details_json},
        {"type": "function", "function": record_unknown_question_json}]


class Me:

    def __init__(self):
        self.openai = OpenAI()
        self.name = "Pablo Conde"
        #reader = PdfReader("me/linkedin.pdf")
        #print(reader)
        self.linkedin = ""
        loader = PDFPlumberLoader("me/linkedin.pdf")
        docs = loader.load_and_split()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=80)
        chunks = text_splitter.split_documents(docs)
        #for page in reader.pages:
        #    text = page.extract_text()
        #    if text:
        #        self.linkedin += text
        self.linkedin = chunks
        with open("me/summary.txt", "r", encoding="utf-8") as f:
            self.summary = f.read()


    def handle_tool_call(self, tool_calls):
        results = []
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)
            print(f"Tool called: {tool_name}", flush=True)
            tool = globals().get(tool_name)
            result = tool(**arguments) if tool else {}
            results.append({"role": "tool","content": json.dumps(result),"tool_call_id": tool_call.id})
        return results
    
    def system_prompt(self):
        system_prompt = f"Estas actuando como {self.name}. Estás respondiendo preguntas sobre {self.name}'s sitio web, \
        particularmente preguntas relacionadas con {self.name} carrera, antecedentes, habilidades y experiencia. \
        Tu responsabilidad es representar {self.name} para que las interacciones en el sitio web sean lo más fieles posible. \
        Se le da un resumen de {self.name} antecedentes y LinkedIn Perfil que puedes utilizar para responder preguntas. \
        Sea profesional y atractivo, como si hablara con un cliente potencial o futuro empleador que encontró el sitio web. \
        Si no sabe la respuesta a alguna pregunta, use su herramienta record_unknown_question para registrar la pregunta que no pudo responder, incluso si se trata de algo trivial o no relacionado con su carrera. \
        Si el usuario participa en una discusión, intente orientarlo para que se ponga en contacto por correo electrónico; solicite su correo electrónico y regístrelo usando su herramienta record_user_details. "

        system_prompt += f"\n\n## Resumen:\n{self.summary}\n\n## LinkedIn Perfil:\n{self.linkedin}\n\n"
        system_prompt += f"En este contexto, por favor charle con el usuario, siempre manteniéndose en el carácter de {self.name}."
        system_prompt += f"Preguntas y respuestas: {preguntas_y_respuestas()}"
        return system_prompt
    
    def chat(self, message, history):
        messages = [{"role": "system", "content": self.system_prompt()}] + history + [{"role": "user", "content": message}]
        done = False
        while not done:
            response = self.openai.chat.completions.create(model="gpt-4o-mini", messages=messages, tools=tools)
            if response.choices[0].finish_reason=="tool_calls":
                message = response.choices[0].message
                tool_calls = message.tool_calls
                results = self.handle_tool_call(tool_calls)
                messages.append(message)
                messages.extend(results)
            else:
                done = True
        return response.choices[0].message.content
    

if __name__ == "__main__":
    me = Me()
    gr.ChatInterface(me.chat, type="messages").launch()
    