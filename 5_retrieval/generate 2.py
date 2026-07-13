from openai import OpenAI
from dotenv import load_dotenv

import os

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

def load_prompt():

    with open(
        "prompts/final_prompt.txt",
        "r"
    ) as f:
        return f.read()
    
def generate_answer(
    question,
    context
):
    prompt = load_prompt()

    formatted_prompt = prompt.format(
        question=question,
        context=context
    )

    response = client.chat.completions.create(
        model="gpt-4.1",
        messages=[
            {
                "role": "user",
                "content": formatted_prompt
            }
        ]
    )

    return response.choices[0].message.content