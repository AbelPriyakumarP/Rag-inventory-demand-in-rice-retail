from typing import Dict, List, Tuple
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from .config import GROQ_API_KEY, GROQ_MODEL
from .embedding_store import retrieve

SYSTEM = """You are a helpful inventory analyst.
Use ONLY the provided context to answer.
If a fact is not present, say you don't have that data.
Be concise and factual; use bullet points or small tables when useful."""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ]
)

def make_rag(k: int = 5):
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY missing in environment.")
    llm = ChatGroq(api_key=GROQ_API_KEY, model=GROQ_MODEL, temperature=0.2, max_tokens=1024)

    def _combine(chunks: List[Tuple[dict, float]]):
        return "\n".join([c[0]["text"] for c in chunks])

    def ask(question: str) -> Dict:
        chunks = retrieve(question, k=k)
        context = _combine(chunks)
        messages = PROMPT.format_messages(question=question, context=context)
        resp = llm.invoke(messages)
        return {
            "answer": resp.content,
            "sources": [{"text": c[0]["text"], "metadata": c[0]["metadata"], "score": c[1]} for c in chunks]
        }

    return ask
