# 🎓 SIT ISE Syllabus RAG Assistant

An AI-powered **Retrieval-Augmented Generation (RAG)** academic assistant built for the **Department of Information Science & Engineering (ISE), Siddaganga Institute of Technology (SIT), Tumakuru**.

The chatbot answers student and faculty queries across all four years of the B.E. curriculum (Semesters I through VIII) with strict source grounding, hierarchical syllabus awareness, and exact PDF page citations.

![SIT ISE Syllabus Bot Demo](assets/demo_screenshot.jpg)

---

## ✨ Key Features

- **Multi-Year Curriculum Coverage:** Indexes official syllabus documents from **First Year (I & II Sem)** through **Fourth Year (VII & VIII Sem)**.
- **Hierarchical Parent–Child Chunking:** Preserves the exact academic structure (`Academic Year → Engineering Year → Semester → Subject Name & Code → Unit I–V / Individual Lab Experiments`) rather than arbitrary text slicing.
- **Query Optimization & Rewriting:** Expands common subject abbreviations (e.g., `FSD`, `DAA`, `DBMS`, `OS`, `AIML`) and detects exhaustive list queries (*"List all lab experiments..."*) to return complete lists without truncation.
- **Hybrid Retrieval (Semantic + Keyword):** Combines **ChromaDB** dense vector search (`all-MiniLM-L6-v2`) with **BM25** exact keyword matching and metadata filtering.
- **Verifiable Page Citations:** Every answer cites the exact source PDF, page number(s), semester, and course code (e.g., `[Source: year4.pdf, Page 12-15, VII & VIII Semester, Software Testing (S7ISI02)]`).
- **Interactive Streamlit Web UI:** Includes an Engineering Year sidebar filter, conversation memory for follow-up questions, and expandable source passage previews.

---

## 🏗️ Architecture & Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend UI** | Streamlit |
| **Orchestration** | LangChain (LCEL) |
| **LLM & Query Rewriter** | Google Gemini (`gemini-3.5-flash-lite` with automatic fallback chain) |
| **Embeddings** | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` (Local) |
| **Vector Store & Retriever** | ChromaDB + BM25 Hybrid Retriever |
| **PDF Parsing** | `pypdf` with custom SIT syllabus structural parser |

---

## 📂 Repository Structure

```text
sit-ise-syllabus-chatbot/
├── app.py                     # Main Streamlit web application & RAG pipeline
├── ingest.py                  # Hierarchical PDF parser & ChromaDB index builder
├── requirements.txt           # Python dependencies
├── README.md                  # Project overview & setup guide
├── DEMO.md                    # Live walkthrough & sample Q&A showcase
├── .gitignore                 # Excludes local secrets and cache files
├── assets/
│   └── demo_screenshot.jpg    # Application screenshot
├── syllabi/                   # Official SIT ISE syllabus PDFs (Year 1 to Year 4)
│   ├── year1.pdf
│   ├── year2.pdf
│   ├── year3.pdf
│   └── year4.pdf
└── chroma_syllabus_db/        # Pre-built persistent vector database
```

---

## 🚀 Local Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Batul2005/sit-ise-syllabus-chatbot.git
cd sit-ise-syllabus-chatbot
```

### 2. Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### 3. Configure Your Gemini API Key
Create a `.streamlit/secrets.toml` file in the project root and add your free API key from [Google AI Studio](https://aistudio.google.com/):
```toml
GOOGLE_API_KEY = "YOUR_GEMINI_API_KEY"
```

### 4. Build the Vector Database *(Optional — already pre-built in `chroma_syllabus_db/`)*
If you update any PDF inside `syllabi/`, rebuild the index:
```bash
python ingest.py
```

### 5. Run the Chatbot
```bash
python -m streamlit run app.py
```

---

## ☁️ Deploying on Streamlit Community Cloud

1. Push this repository to GitHub (ensure `.streamlit/secrets.toml` is ignored via `.gitignore`).
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select repository `Batul2005/sit-ise-syllabus-chatbot`, branch `main`, and main file `app.py`.
4. Under **Advanced settings**, select **Python 3.11** (or `3.12`) and add your secret:
   ```toml
   GOOGLE_API_KEY = "YOUR_GEMINI_API_KEY"
   ```
5. Click **Deploy!** to publish your live public URL.

---

## 📄 License & Disclaimer

Built for academic reference for students and faculty of the **Department of Information Science & Engineering, Siddaganga Institute of Technology, Tumakuru**. Always verify critical academic regulations against official institute circulars.