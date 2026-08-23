"""
Load HF_TOKEN from .env
Accept a query (string) and context (list of retrieved abstracts)
Format them into a prompt — something like "Answer this question using the provided research papers: {query}\n\nContext: {context}"
Send that prompt to Ollama using chat completions and model: llama3.1:8b
Return the generated answer as a string
"""

from typing import List
from langchain_ollama import ChatOllama
from dotenv import load_dotenv
import os
from groq import Groq

load_dotenv()

class Generator:

    """
    Generates answer based on query and context
    """
    def __init__(self):
        
        self.client = ChatOllama(model=os.getenv("GENERATOR_MODEL"), temperature=0, num_predict=800)


    def generate_answers(self,query:str, context:List[str])-> str:

        """
        Generates answer on the basis of query and context
        """

        context = "\n\n".join(c[:600] for c in context)
        prompt = (
            f"You are a research assistant. Answer the question using ONLY the provided abstracts. "
            f"Be direct and concise. Do not add hedging phrases like 'the abstracts mention' or 'based on the provided papers'. "
            f"Just state the facts. If the answer isn't in the abstracts, say 'This information is not available in the provided papers.' "
            f"Do not explain your reasoning process.\n\n"
            f"Question: {query}\n\n"
            f"Abstracts:\n{context}"
        )
        return self.client.invoke(prompt).content    

if __name__ == "__main__":
    print (" Generator starting..")
    query="Machine Learning papers"
    context = ["Machine Learning papers is a very diverse topic."]
    generator = Generator()
    answer= generator.generate_answers(query=query, context=context)
    print(answer)
