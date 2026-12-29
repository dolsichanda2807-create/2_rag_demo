# 2_rag_demo
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
import base64
import os
import streamlit as st
import truststore

truststore.inject_into_ssl()

from dotenv import load_dotenv
load_dotenv()


def encode_image(image_file):
    return base64.b64encode(image_file.read()).decode()


GROQ_API_KEY = os.getenv("GROQ_API_KEY")

llm = ChatGroq(
    model="qwen/qwen3.8-27b",
    api_key=GROQ_API_KEY
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant that can describe images."),
        (
            "human",
            [
                {"type": "text", "text": "{input}"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:{mime_type};base64,{image}",
                    },
                },
            ],
        ),
    ]
)

chain = prompt | llm

uploaded_file = st.file_uploader(
    "Upload your image",
    type=["jpg", "jpeg", "png"]
)

question = st.text_input("Enter a question")

if question and uploaded_file is not None:
    image = encode_image(uploaded_file)

    response = chain.invoke({
        "input": question,
        "image": image,
        "mime_type": uploaded_file.type
    })

    st.write(response.content)
