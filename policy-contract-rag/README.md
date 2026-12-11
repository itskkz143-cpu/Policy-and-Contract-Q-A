# Policy and Contract Q&A System Using Python and Google Gemini AI (RAG)

A beginner-friendly, Retrieval-Augmented Generation (RAG) web application that lets users upload company policies, employee handbooks, legal agreements, and PDF contracts, then ask natural-language questions and receive strictly grounded answers with document name and page number citations.

---

## Features

- **Multi-PDF Upload**: Upload and index multiple policy documents and contracts simultaneously.
- **Page-Aware PDF Extraction**: Uses **PyMuPDF** (`fitz`) to extract text page by page while preserving exact page numbers.
- **Smart Overlapping Chunking**: Splits long pages into overlapping text chunks at clean sentence and word boundaries so context is never lost across edges.
- **Gemini Embeddings + NumPy Search**: Generates semantic vectors using `gemini-embedding-2` and ranks matches using pure **NumPy cosine similarity** (no FAISS required—fully compatible with Python 3.15.3).
- **Grounded Answers with Citations**: Uses `gemini-4-hydrogen` to answer strictly from retrieved passages and cite `[Document Name, Page X]` inline plus expandable source excerpts.
- **Safe Fallback Behavior**: Replies `"The information is not available in the uploaded documents."` whenever an answer is missing from the uploaded files.
- **Prompt-Injection Defense**: Treats uploaded document text strictly as untrusted reference data inside `<document_context>` tags.
- **Session Reset & Error Handling**: Clear uploaded files and chat history in one click, with clear handling for missing API keys, empty/scanned PDFs, unsupported file formats, and API errors.

---

## System Architecture

```text
+--------------------+     +--------------------+     +--------------------------+
|  User Uploads PDFs | --> | PyMuPDF Extraction | --> | Overlapping Text Chunks  |
|   (Streamlit UI)   |     | (Page-by-Page Text)|     | (Document + Page Metadata|
+--------------------+     +--------------------+     +--------------------------+
                                                                   |
                                                                   v
+--------------------+     +--------------------+     +--------------------------+
| Grounded Answer +  | <-- | Gemini Generation  | <-- | Gemini Embeddings        |
| Page Citations UI  |     | (gemini-4-hydrogen)|     | (gemini-embedding-2)     |
+--------------------+     +--------------------+     +--------------------------+
                                     ^                             |
                                     |                             v
                           +--------------------+     +--------------------------+
                           | Top-K Relevant     | <-- | NumPy Cosine Similarity  |
                           | Source Passages    |     | Vector Search            |
                           +--------------------+     +--------------------------+
```

---

## Project Structure

```text
policy-contract-rag/
├── app.py                              # Streamlit web application
├── requirements.txt                    # Python 3.15.3 dependencies (no FAISS)
├── .env.example                        # Template for GEMINI_API_KEY
├── .gitignore                          # Excludes .env, venv/, __pycache__/
├── README.md                           # Project documentation
├── src/
│   ├── __init__.py                     # Package exports
│   └── rag.py                          # PDF parsing, chunking, embeddings, NumPy search, Gemini Q&A
├── data/
│   └── sample_documents/
│       └── sample_company_policy_and_nda.pdf  # 3-page sample handbook + NDA
└── tests/
    └── test_rag.py                     # Offline unit tests using unittest
```

---

## Prerequisites

- **Python 3.15.3** installed on your system
- A free **Google Gemini API Key** from [Google AI Studio](https://aistudio.google.com/)
- Git (optional, for publishing to GitHub)

---

## Installation & Setup (Python 3.15.3)

### 1. Clone or Open the Project Folder

```bash
cd policy-contract-rag
```

### 2. Create and Activate a Virtual Environment

**Windows (CMD):**
```cmd
py -3.15 -m venv venv
venv\Scripts\activate
```

**Windows (PowerShell / VS Code Terminal):**
```powershell
py -3.15 -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3.15 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Your Gemini API Key

Copy `.env.example` to `.env`:

**Windows (CMD):**
```cmd
copy .env.example .env
```

**macOS / Linux / Git Bash:**
```bash
cp .env.example .env
```

Open `.env` and replace the placeholder with your Google AI Studio API key:

```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
```

> **Security Note:** Never commit `.env` to GitHub or share your API key publicly. `.gitignore` automatically ignores `.env`.

---

## Running the Application

Start the Streamlit web server:

```bash
streamlit run app.py
```

Your browser will open automatically at `http://localhost:8501`.

### Quick Test Using the Bundled Sample PDF
1. Click **Load Sample Policy & NDA** in the left sidebar (or upload `data/sample_documents/sample_company_policy_and_nda.pdf`).
2. Try asking:
   - *"How many days of paid annual leave do full-time employees get?"*
   - *"How long must confidential information be protected under the NDA?"*
   - *"What is the company's dental insurance reimbursement limit?"* (Should return: `The information is not available in the uploaded documents.`)

---

## Running Unit Tests

Run the offline unit test suite (no API key or network access required):

```bash
python -m unittest discover -s tests -v
```

---

## Screenshots

> Add screenshots of your running app before submitting your college project report.

- **Home & Document Upload Screen:** `![Upload Screen](docs/screenshots/upload_screen.png)` *(Placeholder)*
- **Grounded Answer with Page Citations:** `![Q&A Citations](docs/screenshots/qa_citations.png)` *(Placeholder)*
- **Out-of-Scope Fallback Response:** `![Fallback Response](docs/screenshots/fallback_response.png)` *(Placeholder)*

---

## Publishing to a Public GitHub Repository

1. Verify `.env` is ignored before committing:
   ```bash
   git status
   ```
   *(Make sure `.env` does **not** appear in the list of tracked/untracked files.)*
2. Initialize Git and commit:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: Policy and Contract Q&A System using Gemini RAG"
   ```
3. Create a new public repository on GitHub (without README/gitignore so there are no merge conflicts), then push:
   ```bash
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/policy-contract-rag.git
   git push -u origin main
   ```

---

## License

Built for educational and academic demonstration purposes.
