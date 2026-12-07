import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Set your Gemini API key
os.environ["GOOGLE_API_KEY"] = "AIzaSyA90vYe5gC81A9GhA4VtQBSmF9wGifYLGw"

DB_DIR = "./chroma_syllabus_db"

def format_docs(docs):
    formatted = []
    for doc in docs:
        meta = doc.metadata
        citation = (
            f"Source: {meta.get('academic_year')} | {meta.get('semester')} | "
            f"{meta.get('course_title')} ({meta.get('course_code')}) | "
            f"{meta.get('section')} | PDF Page {meta.get('pages')} ({meta.get('source_file')})"
        )
        formatted.append(f"=== {citation} ===\n{doc.page_content}")
    return "\n\n".join(formatted)

def start_chatbot():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

    # MMR retrieves diverse chunks (all Units I-V or complete Lab lists without duplicates)
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 10, "fetch_k": 30, "lambda_mult": 0.7}
    )

    primary_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", max_retries=2)
    fallback_1 = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", max_retries=2)
    fallback_2 = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", max_retries=2)
    llm = primary_llm.with_fallbacks([fallback_1, fallback_2])

    prompt = ChatPromptTemplate.from_template("""
    You are an academic syllabus assistant for the Department of Information Science & Engineering (SIT, Tumakuru).
    Answer the student's question strictly using the provided syllabus context.

    Rules:
    1. Always state the Academic Year, Semester, Course Code, Course Title, and PDF Page citation(s).
    2. When asked for a subject's syllabus, list all Units (Unit I through Unit V) with their topics and textbooks if present in the context.
    3. When asked for lab experiments/exercises, list all numbered experiments completely.
    4. Do not mix up courses from different semesters or years.
    5. If the answer is genuinely not present in the context, state: "I cannot find that in the provided syllabus documents."

    Context:
    {context}

    Question: {question}

    Answer:
    """)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    print("\n=== Department Syllabus Chatbot Ready (type 'exit' to quit) ===\n")
    while True:
        query = input("Ask about your syllabus: ").strip()
        if query.lower() in ["exit", "quit"]:
            break
        if not query:
            continue

        print("\nSearching syllabi...\n")
        try:
            response = rag_chain.invoke(query)
            print(f"Bot:\n{response}\n" + "-" * 60 + "\n")
        except Exception as e:
            print(f"Temporary API error: {e}\nPlease try again in a few seconds.\n")

if __name__ == "__main__":
    start_chatbot()