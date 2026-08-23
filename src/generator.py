"""
Generate an answer from a query and retrieved abstracts.
Backend is chosen by GENERATOR_MODEL:
  - Ollama-style names (e.g. 'llama3.1:8b') run locally via Ollama
  - Groq-style names (e.g. 'llama-3.3-70b-versatile') run via the Groq API
"""
from typing import List
import os
from dotenv import load_dotenv

load_dotenv()

class Generator:
    def __init__(self):
        model = os.getenv("GENERATOR_MODEL", "llama3.1:8b")
        # Ollama tags contain a colon (name:tag); Groq model ids do not.
        if ":" in model:
            from langchain_ollama import ChatOllama
            self.client = ChatOllama(model=model, temperature=0, num_predict=800)
        else:
            from langchain_groq import ChatGroq
            self.client = ChatGroq(
                model=model,
                api_key=os.getenv("GROQ_API_KEY"),
                temperature=0,
                max_tokens=800,
            )

    def generate_answers(self, query: str, context: List[str]) -> str:
        context = "\n\n".join(c[:600] for c in context)
        prompt = (
            "You are a research assistant. Answer the question using ONLY the provided abstracts. "
            "Be direct and concise. If the answer isn't in the abstracts, say "
            "'This information is not available in the provided papers.'\n\n"
            f"Question: {query}\n\nAbstracts:\n{context}"
        )
        return self.client.invoke(prompt).content


if __name__ == "__main__":
    g = Generator()
    # print model being used
    print(f"Using model: {os.getenv('GENERATOR_MODEL')}")
    print(g.generate_answers("Machine learning papers", ["Machine learning is a diverse topic."]))