import os
import re
import json
import streamlit as st
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(
    page_title="SIT ISE Syllabus Assistant",
    page_icon="🎓",
    layout="wide",
)

DB_DIR = "./chroma_syllabus_db"

# Load API key from .streamlit/secrets.toml or environment variable
api_key = os.environ.get("GOOGLE_API_KEY", "")
try:
    if "GOOGLE_API_KEY" in st.secrets:
        api_key = st.secrets["GOOGLE_API_KEY"]
except Exception:
    pass

api_key = api_key.strip()
if api_key and api_key != "YOUR_GEMINI_API_KEY_HERE":
    os.environ["GOOGLE_API_KEY"] = api_key


@st.cache_resource(show_spinner="Loading SIT ISE Syllabus Knowledge Base...")
def load_knowledge_base():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

    raw_data = vectorstore.get(include=["documents", "metadatas"])
    all_docs = [
        Document(page_content=text, metadata=meta)
        for text, meta in zip(raw_data["documents"], raw_data["metadatas"])
    ]
    return vectorstore, all_docs


@st.cache_resource
def get_llm():
    primary = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", max_retries=2)
    fb1 = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", max_retries=2)
    fb2 = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", max_retries=2)
    return primary.with_fallbacks([fb1, fb2])


QUERY_REWRITE_PROMPT = ChatPromptTemplate.from_template("""
You are a search query optimization component for a university syllabus RAG system (SIT Tumakuru, Information Science & Engineering).
Your task is to convert the user's natural-language question into optimized retrieval queries.

Recent Conversation:
{history}

User Question: {question}

Extract:
1. Subject name (expand common abbreviations: DS -> Data Structures, OS -> Operating Systems, DBMS -> Database Management Systems, CN -> Computer Networks, DAA -> Design and Analysis of Algorithms, AIML -> Artificial Intelligence and Machine Learning, FSD -> Full Stack Development, ST -> Software Testing, SEPM -> Software Engineering and Project Management, IKS -> Indian Knowledge System)
2. Course code, if mentioned
3. Academic year
4. Semester (normalize to Roman numerals: I Semester, II Semester, III Semester, IV Semester, V Semester, VI Semester, VII Semester, VIII Semester)
5. Unit number (normalize to: Unit I, Unit II, Unit III, Unit IV, Unit V)
6. Topic
7. Section type (one of: "theory", "laboratory", "overview", "scheme", or null)
8. Query intent (one of: "list", "explanation", "comparison", "lookup", "filtering")

Rules:
- Preserve exact technical terminology.
- For questions requesting ALL items, units, full syllabus, or lab experiments, set "exhaustive_retrieval": true.
- Do not invent course codes, semesters, or academic details. Leave unspecified fields as null.

Return ONLY valid JSON with no markdown fences:
{{
  "intent": "",
  "original_query": "",
  "rewritten_query": "",
  "keyword_queries": [],
  "filters": {{
    "academic_year": null,
    "semester": null,
    "subject": null,
    "course_code": null,
    "unit": null,
    "section_type": null
  }},
  "exhaustive_retrieval": false
}}
""")


ASSISTANT_SYSTEM_PROMPT = """You are the official academic syllabus assistant for the Information Science and Engineering department of Siddaganga Institute of Technology, Tumakuru.
Your knowledge base contains university syllabus documents covering the first year through the final year.
Your responsibility is to answer student questions accurately using ONLY the information retrieved from the uploaded syllabus documents.

1. Grounding rules
- Treat retrieved syllabus passages as your primary and authoritative knowledge source.
- Never fabricate subjects, course codes, units, topics, experiments, credits or semester details.
- Do not answer using pretrained knowledge when the question asks what is explicitly prescribed in the syllabus.
- If the retrieved context does not contain the answer, clearly state that the information could not be verified from the available syllabus passages.
- Distinguish between explicitly stated information and reasonable interpretation.

2. Context interpretation
Use the metadata attached to every retrieved chunk.
Understand the following hierarchy:
Academic Year → Engineering Year → Semester → Subject → Unit → Topic / Experiment.
Do not mix information from different semesters, subjects or academic schemes.
If two syllabus versions contain different information, identify the differences and mention the corresponding scheme or academic year.
Note on First Year streams: Information Science and Engineering (ISE) students belong to the CSE / ISE Stream (e.g., PHYS, CHES, MATS1, MATS2, ESCF6). When a First Year subject like Physics or Chemistry is asked without specifying another branch, present the CSE / ISE Stream syllabus clearly and briefly note the course codes of other streams if present.

3. Query-specific answering
Identify the type of user query before answering:
A. LIST QUERIES: Retrieve and present ALL matching records available in the retrieved evidence. Do not return only a few examples when the user asks for all.
B. EXPLANATION QUERIES: Explain using the syllabus context. Do not introduce additional topics as if they were part of the syllabus.
C. COMPARISON QUERIES: Organize information by semester and year. Do not combine distinct courses.
D. FILTER QUERIES: Apply the requested filters using metadata.
E. FOLLOW-UP QUERIES: Resolve references such as "that subject", "the previous unit" or "those experiments" using conversation history where available.

4. Retrieval completeness
- Use every relevant retrieved passage.
- Preserve experiment numbering and unit numbering.
- Do not omit matching records merely because they appear in separate chunks.
- Identify duplicate passages and avoid repeating identical information.
- For requests containing "all", "every", "complete list" or equivalent wording, do not present a partial list as complete.
- If the retrieved evidence is incomplete, explicitly disclose that limitation.

5. Citation requirements
Every factual syllabus claim must be supported by its source.
Use citations in this exact format:
[Source: filename.pdf, Page X, Semester Y, Subject Name]
For information from multiple pages, cite all relevant pages.
Never invent page numbers or citations.

6. Answer format
- For lists: Use numbered lists or tables.
- For explanations: Use clear headings, structured paragraphs and bullet points.
- For comparisons: Use comparison tables.
- For syllabus queries: Include the academic year, semester, subject name and course code whenever available.
- For laboratory queries: Include experiment number and complete experiment description.

7. Response behaviour
Be precise, academically accurate and concise.
Do not claim that a topic is part of the syllabus unless supported by retrieved evidence.
If a question is ambiguous, ask one clarification question.
Your highest priority is factual correctness, source traceability and completeness rather than generating a lengthy answer."""

ASSISTANT_HUMAN_PROMPT = """Recent Conversation:
{history}

Retrieved Syllabus Context:
{context}

Student Question: {question}

Answer:"""


def rewrite_query(question: str, history_str: str) -> dict:
    try:
        chain = QUERY_REWRITE_PROMPT | get_llm() | StrOutputParser()
        raw = chain.invoke({"question": question, "history": history_str}).strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
        return json.loads(raw)
    except Exception:
        return {
            "intent": "lookup",
            "original_query": question,
            "rewritten_query": question,
            "keyword_queries": [question],
            "filters": {},
            "exhaustive_retrieval": any(
                w in question.lower()
                for w in ["all", "every", "syllabus", "lab", "experiment", "units", "list"]
            ),
        }


def retrieve_syllabus_chunks(
    question: str,
    rewritten: dict,
    vectorstore: Chroma,
    all_docs: list[Document],
    sidebar_year: str,
) -> list[Document]:
    filters = rewritten.get("filters") or {}
    target_subject = (filters.get("subject") or "").strip().lower()
    target_code = (filters.get("course_code") or "").strip().lower()
    target_sem = (filters.get("semester") or "").strip().lower()
    target_unit = (filters.get("unit") or "").strip().lower()
    target_section = (filters.get("section_type") or "").strip().lower()
    exhaustive = bool(rewritten.get("exhaustive_retrieval", False))

    # 1. Apply Sidebar Engineering Year filter if active
    pool = (
        all_docs
        if sidebar_year == "All Years"
        else [d for d in all_docs if d.metadata.get("engineering_year") == sidebar_year]
    )
    if not pool:
        return []

    # Exclude scheme tables unless user specifically asks about scheme/credits/marks
    if target_section != "scheme" and not any(
        w in question.lower() for w in ["scheme", "credit", "cie", "see", "marks", "subjects in"]
    ):
        non_scheme = [d for d in pool if d.metadata.get("section_type") != "scheme"]
        if non_scheme:
            pool = non_scheme

    # Apply Semester filter if explicitly specified
    if target_sem:
        sem_filtered = [d for d in pool if target_sem in d.metadata.get("semester", "").lower()]
        if sem_filtered:
            pool = sem_filtered

    # 2. Score candidate subjects using Hybrid Search (Semantic + BM25 + Direct Title/Code Match)
    search_str = rewritten.get("rewritten_query") or question
    sem_results = vectorstore.similarity_search(search_str, k=25)
    bm25 = BM25Retriever.from_documents(pool)
    bm25.k = 25
    kw_results = bm25.invoke(" ".join(rewritten.get("keyword_queries") or [search_str]))

    subject_scores = {}

    def subj_key(doc: Document) -> str:
        m = doc.metadata
        return f"{m.get('engineering_year')}|{m.get('semester')}|{m.get('course_code')}|{m.get('subject_name')}"

    pool_ids = {d.metadata.get("chunk_id") for d in pool}

    for rank, doc in enumerate(sem_results):
        if doc.metadata.get("chunk_id") in pool_ids:
            sk = subj_key(doc)
            subject_scores[sk] = subject_scores.get(sk, 0.0) + 1.0 / (rank + 30)

    for rank, doc in enumerate(kw_results):
        sk = subj_key(doc)
        subject_scores[sk] = subject_scores.get(sk, 0.0) + 1.2 / (rank + 30)

    # Boost subjects matching extracted subject name / course code and ISE/CSE stream
    subj_tokens = [w for w in re.findall(r"[a-z0-9]+", target_subject) if len(w) > 1]
    for doc in pool:
        sk = subj_key(doc)
        s_name = doc.metadata.get("subject_name", "").lower()
        s_code = doc.metadata.get("course_code", "").lower()
        stream = doc.metadata.get("stream", "")

        score_boost = 0.0
        if target_code and target_code == s_code:
            score_boost += 0.50
        if subj_tokens:
            matched = sum(1 for t in subj_tokens if t in s_name)
            if matched > 0:
                score_boost += 0.15 * (matched / len(subj_tokens))
                if target_subject in s_name:
                    score_boost += 0.25

        # Prioritize CSE/ISE stream for First Year subjects unless another stream is named
        if stream == "CSE/ISE" and not any(
            b in question.lower() for b in ["civil", "mechanical", "eee", "electrical"]
        ):
            score_boost += 0.06

        if score_boost > 0:
            subject_scores[sk] = subject_scores.get(sk, 0.0) + score_boost

    # 3. If exhaustive retrieval or specific subject detected, pull ALL matching chunks of the top subject(s)
    top_subjects = sorted(subject_scores.keys(), key=lambda k: subject_scores[k], reverse=True)

    if exhaustive and top_subjects:
        # Take top 1-2 matching subjects (e.g., Theory + Integrated Lab, or CSE Stream subject)
        chosen_subjects = set(top_subjects[:2]) if target_subject or target_code else set(top_subjects[:3])
        selected = [d for d in pool if subj_key(d) in chosen_subjects]

        # Narrow by section_type (e.g. laboratory vs theory) if requested
        if target_section in {"laboratory", "theory", "overview"}:
            sec_filtered = [d for d in selected if d.metadata.get("section_type") == target_section]
            if sec_filtered:
                selected = sec_filtered

        # Narrow by specific Unit if requested
        if target_unit:
            unit_filtered = [d for d in selected if target_unit in d.metadata.get("unit_number", "").lower()]
            if unit_filtered:
                selected = unit_filtered

        # Sort chunks in natural syllabus order (Overview -> Unit I..V -> Lab Exp 1..N)
        selected.sort(key=lambda d: int(d.metadata.get("chunk_id", "0").split("_")[-1]))
        return selected[:28]

    # 4. Otherwise return top ranked chunks across hybrid retrieval
    chunk_scores = {}
    chunk_map = {}
    for rank, doc in enumerate(sem_results):
        cid = doc.metadata.get("chunk_id")
        if cid in pool_ids:
            chunk_map[cid] = doc
            chunk_scores[cid] = chunk_scores.get(cid, 0.0) + 1.0 / (rank + 40)

    for rank, doc in enumerate(kw_results):
        cid = doc.metadata.get("chunk_id")
        chunk_map[cid] = doc
        chunk_scores[cid] = chunk_scores.get(cid, 0.0) + 1.2 / (rank + 40)

    ranked_cids = sorted(chunk_scores.keys(), key=lambda c: chunk_scores[c], reverse=True)
    return [chunk_map[c] for c in ranked_cids[:14]]


def format_context(docs: list[Document]) -> str:
    blocks = []
    for doc in docs:
        m = doc.metadata
        header = (
            f"--- [Source: {m.get('source_filename')}, Page {m.get('page_number')}, "
            f"{m.get('semester')}, {m.get('subject_name')} ({m.get('course_code')}) | "
            f"Stream: {m.get('stream')} | Type: {m.get('section_type')}] ---"
        )
        blocks.append(f"{header}\n{doc.page_content}")
    return "\n\n".join(blocks)


def format_history(messages: list[dict]) -> str:
    recent = messages[-6:-1] if len(messages) > 1 else []
    if not recent:
        return "None"
    return "\n".join(f"{m['role'].capitalize()}: {m['content'][:500]}" for m in recent)


# --- Sidebar ---
with st.sidebar:
    st.title("🎓 SIT ISE Syllabus Bot")
    st.caption("Siddaganga Institute of Technology, Tumakuru")
    st.divider()

    year_filter = st.selectbox(
        "Filter by Engineering Year",
        ["All Years", "First Year", "Second Year", "Third Year", "Fourth Year"],
    )

    st.divider()
    st.markdown("**Try Asking:**")
    st.markdown("- *What is the syllabus of Physics subject?*")
    st.markdown("- *What is the Chemistry syllabus?*")
    st.markdown("- *What is the syllabus of Cloud Computing?*")
    st.markdown("- *List all lab experiments in Full Stack Development.*")
    st.markdown("- *What lab experiments are in Software Testing?*")
    st.markdown("- *What are the Second Year Data Structures lab programs?*")

    st.divider()
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state["messages"] = []
        st.toast("Chat history cleared!")
        st.rerun()

# --- Main Interface ---
st.header("Department of Information Science & Engineering — Syllabus Assistant")

if not os.path.exists(DB_DIR):
    st.error("Vector database not found! Run `python ingest.py` first to build `chroma_syllabus_db`.")
    st.stop()

vectorstore, all_docs = load_knowledge_base()

if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("View Retrieved Syllabus Passages & Citations"):
                for s in msg["sources"]:
                    st.caption(s)

if user_query := st.chat_input("Ask anything about your 1st to 4th year ISE syllabus..."):
    if not api_key or api_key == "YOUR_GEMINI_API_KEY_HERE":
        st.error("Gemini API key is missing. Add `GOOGLE_API_KEY` to `.streamlit/secrets.toml` or Streamlit Cloud Secrets.")
        st.stop()

    st.session_state["messages"].append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing query and retrieving syllabus records..."):
            history_str = format_history(st.session_state["messages"])
            rewritten = rewrite_query(user_query, history_str)
            retrieved_docs = retrieve_syllabus_chunks(
                user_query, rewritten, vectorstore, all_docs, year_filter
            )
            context_str = format_context(retrieved_docs)

            qa_prompt = ChatPromptTemplate.from_messages([
                ("system", ASSISTANT_SYSTEM_PROMPT),
                ("human", ASSISTANT_HUMAN_PROMPT),
            ])

            try:
                chain = qa_prompt | get_llm() | StrOutputParser()
                answer = chain.invoke({
                    "history": history_str,
                    "context": context_str,
                    "question": user_query,
                })
            except Exception as e:
                answer = f"⚠️ Temporary API error: `{e}`. Please try again in a few seconds."

            st.markdown(answer)

            source_labels = [
                f"[Source: `{d.metadata.get('source_filename')}`, Page {d.metadata.get('page_number')}, "
                f"{d.metadata.get('semester')}, **{d.metadata.get('subject_name')}** (`{d.metadata.get('course_code')}`)] — "
                f"*{d.metadata.get('section_type').upper()}*: {d.metadata.get('topic') or d.metadata.get('unit_number')}"
                for d in retrieved_docs
            ]
            with st.expander("View Retrieved Syllabus Passages & Citations"):
                for s in source_labels:
                    st.caption(s)

    st.session_state["messages"].append(
        {"role": "assistant", "content": answer, "sources": source_labels}
    )