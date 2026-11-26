
# 🤖 FinanceGPT — AI Finance Tutor & RAG Chatbot

FinanceGPT is an interactive AI-powered financial education
application built using Streamlit. It enables students to explore
financial concepts, ask questions about finance, upload financial
PDF documents, and experiment with Retrieval-Augmented Generation
(RAG).

The project is designed for workshops on Generative AI, AI in Finance,
financial literacy, and Large Language Models.

---

## 🎯 Project Objectives

This application demonstrates how Generative AI can be applied
to finance education and financial document analysis.

Students can:

- Ask questions about finance in natural language.
- Understand financial concepts using simple explanations.
- Upload annual reports, financial reports, RBI publications,
  textbook chapters, and other PDF documents.
- Ask questions about uploaded documents.
- Retrieve relevant passages using semantic similarity.
- Generate contextual answers using an LLM.
- Inspect the source passages supporting the response.
- Understand how embeddings and vector similarity work.
- Explore a practical Retrieval-Augmented Generation pipeline.

---

## ✨ Features

### 1. AI Finance Tutor

Ask questions such as:

- What is a mutual fund?
- Explain the Sharpe ratio.
- What is inflation?
- What is the difference between stocks and bonds?
- Explain compound interest with an example.
- What is diversification?
- What is the time value of money?
- What is ROI?
- What is the P/E ratio?

FinanceGPT aims to explain financial concepts in simple,
student-friendly language with examples.

### 2. Financial Document Upload

Upload PDF documents such as:

- Company annual reports
- Corporate financial statements
- RBI publications
- Financial textbook chapters
- Investment research reports
- Banking and economic reports
- Financial policy documents

### 3. Retrieval-Augmented Generation (RAG)

The application demonstrates the complete RAG workflow:

**PDF → Text Extraction → Chunking → Embeddings →
Semantic Retrieval → LLM → Answer**

### 4. Document-Based Question Answering

Example questions:

- What was the company's revenue in FY2025?
- What were the major expenses?
- What are the key financial risks?
- Summarize the annual report.
- What are the company's growth opportunities?
- What does the document say about profitability?
- Explain the findings of this report.

### 5. Source Transparency

The application displays retrieved document passages along
with page numbers and similarity scores.

This enables students to examine the evidence used to
generate an answer.

### 6. Finance Concept Explorer

The concept explorer contains explanations and examples
for commonly used financial concepts.

### 7. Interactive Financial Calculators

The application includes:

- Compound interest calculator
- Sharpe ratio calculator
- ROI calculator

### 8. RAG Analytics

Students can inspect:

- Number of pages processed
- Number of text chunks
- Chunk distribution by page
- Chunk-length distribution
- Extracted text
- Individual chunks

---

## 🧠 Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application programming |
| Streamlit | Interactive web interface |
| Sentence Transformers | Text embeddings |
| Scikit-learn | Cosine similarity |
| PyPDF | PDF text extraction |
| Plotly | Interactive visualizations |
| Pandas | Data processing |
| OpenAI API | Cloud-based LLM responses |
| Ollama | Local LLM inference |
| Requests | Ollama API communication |

---

## 🔄 How the RAG Pipeline Works

### Step 1: Document Upload

The user uploads a PDF file through the Streamlit interface.

Examples include annual reports, financial textbooks,
and economic reports.

### Step 2: Text Extraction

The PDF parser extracts text from each page.

The application records the page number for source referencing.

### Step 3: Chunking

Long text is divided into smaller passages called chunks.

Chunking helps the retrieval system search smaller,
more manageable pieces of information.

Overlapping chunks help preserve context between
consecutive segments.

### Step 4: Embedding Generation

Each chunk is converted into a numerical vector using
a Sentence Transformer model.

Embeddings represent the semantic characteristics
of the text.

### Step 5: Question Embedding

The user's question is also converted into an embedding.

### Step 6: Semantic Retrieval

Cosine similarity compares the question embedding
with the embeddings of the document chunks.

The most relevant chunks are selected.

### Step 7: Prompt Construction

The retrieved passages and user question are combined
into a prompt.

### Step 8: LLM Generation

The language model generates an answer using the
retrieved document context.

### Step 9: Answer and Sources

FinanceGPT displays the generated answer and the
retrieved source passages.

---

## 🏗️ Project Structure

```text
FinanceGPT/
│
├── app.py
├── requirements.txt
├── README.md
│
└── Optional:
    ├── .streamlit/
    │   └── secrets.toml
    └── sample_documents/
        ├── annual_report.pdf
        └── financial_report.pdf
```

---

## 🚀 Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/FinanceGPT.git
```

Navigate to the project directory:

```bash
cd FinanceGPT
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it.

Windows:

```bash
venv\Scripts\activate
```

macOS/Linux:

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 🔑 Configure OpenAI

To use OpenAI as the language model, select OpenAI
from the AI Provider menu.

Enter your API key in the sidebar.

You can also configure the key using Streamlit secrets.

Create:

```text
.streamlit/secrets.toml
```

Add:

```toml
OPENAI_API_KEY = "your-api-key"
```

For deployment, use the Secrets configuration in
Streamlit Community Cloud.

Never upload API keys to GitHub.

---

## 🖥️ Configure Ollama (Local AI)

Ollama allows students to run supported language models
locally without sending prompts to an external LLM provider.

### Step 1: Install Ollama

Download and install Ollama:

https://ollama.com/

### Step 2: Download a Model

For example:

```bash
ollama pull llama3.1
```

### Step 3: Start Ollama

```bash
ollama serve
```

### Step 4: Run FinanceGPT

Start Streamlit:

```bash
streamlit run app.py
```

Select Ollama from the AI Provider menu.

Choose the model you downloaded.

The default local API URL is:

```text
http://localhost:11434
```

Ollama performance depends on the computer's hardware
and the selected model.

---

## 📄 Using Document Q&A

1. Open FinanceGPT.
2. Upload a financial PDF using the sidebar.
3. Select the embedding model.
4. Configure chunk size and overlap.
5. Click **Process Document**.
6. Wait for the document processing to complete.
7. Open the Document Q&A section.
8. Enter a question about the document.
9. Click Ask FinanceGPT.
10. Review the generated answer.
11. Inspect the retrieved source passages and page numbers.

---

## 🧪 Workshop Demonstration

### Demonstration 1: Basic AI Finance Tutor

Ask:

> What is a mutual fund?

Discuss:

- Natural language interaction
- LLM-generated explanations
- Prompting
- Generative AI in education

### Demonstration 2: Financial Concepts

Ask:

> Explain the Sharpe ratio with a numerical example.

Discuss:

- Financial formulas
- AI explanations
- Risk-adjusted returns
- Educational AI

### Demonstration 3: Annual Report Q&A

Upload a company's annual report.

Ask:

> What was the company's revenue in FY2025?

Discuss:

- Document extraction
- Context retrieval
- AI-generated answers
- Source verification

### Demonstration 4: Risk Analysis

Ask:

> What are the major risk factors mentioned in the report?

Discuss:

- Semantic search
- Contextual retrieval
- Financial risk analysis
- LLM interpretation

### Demonstration 5: Compare AI with the Source

Ask a question and inspect the retrieved passages.

Discuss:

- Grounding
- Hallucination
- Citation
- Accuracy
- Limitations of RAG

---

## 📚 Educational Concepts Demonstrated

This application introduces:

- Artificial Intelligence
- Generative AI
- Large Language Models
- Prompt engineering
- Natural Language Processing
- Text extraction
- Text chunking
- Embeddings
- Semantic similarity
- Cosine similarity
- Information retrieval
- Retrieval-Augmented Generation
- Context-grounded AI
- Hallucination
- AI limitations
- Financial literacy

---

## ⚙️ Embedding Models

The application supports:

### all-MiniLM-L6-v2

A compact sentence embedding model that provides
a useful balance between speed and semantic retrieval
performance for educational demonstrations.

### all-mpnet-base-v2

A larger sentence embedding model that may provide
stronger semantic representations, with higher
computational requirements.

The selected model is downloaded automatically
when first used.

---

## 📊 Chunking Parameters

### Chunk Size

Controls the approximate number of characters
included in each text segment.

Smaller chunks:

- More focused passages
- Potentially better retrieval precision
- May lose surrounding context

Larger chunks:

- More context per passage
- Potentially less precise retrieval
- More text supplied to the LLM

### Chunk Overlap

Controls the amount of text shared between
consecutive chunks.

Overlap helps prevent important information
from being split across chunk boundaries.

Students can experiment with these parameters
and compare retrieval quality.

---

## ⚠️ Limitations

- Scanned PDFs may require OCR.
- Complex tables may not be extracted accurately.
- Text extraction quality depends on PDF structure.
- Chunking may split sentences or financial tables.
- Semantic retrieval may select irrelevant passages.
- Similarity scores are not probabilities of correctness.
- LLMs can still generate incorrect answers.
- RAG does not eliminate hallucinations.
- Financial calculations should be independently verified.
- Large embedding models require more resources.
- Local LLM performance depends on hardware.

---

## 🔒 Privacy

When using Ollama, language model inference can be
performed locally, depending on the configuration.

When using OpenAI, the question and any retrieved
document context sent to the API are processed
through the selected API provider.

Do not upload confidential, personal, or sensitive
financial documents without appropriate authorization.

---

## ⚖️ Disclaimer

FinanceGPT is developed for educational and workshop
purposes.

It is not a financial advisor and does not provide
personalized investment, legal, tax, or financial advice.

AI-generated answers may contain inaccuracies.
Verify financial information using reliable sources.

---

## ☁️ Deployment on Streamlit Community Cloud

1. Upload `app.py`, `requirements.txt`, and `README.md`
   to a GitHub repository.
2. Open Streamlit Community Cloud.
3. Connect your GitHub repository.
4. Select `app.py` as the application entry point.
5. Deploy the application.
6. Configure your API key under Streamlit Secrets
   if using OpenAI.

### Important deployment note

The embedding model is downloaded when first loaded.
The initial application startup may take longer.

Large PDFs and embedding models may also require
additional memory.

Ollama generally requires a locally running server,
so cloud deployments should use a compatible hosted
LLM provider or another accessible inference service.

---

## 🎓 Suggested Workshop Activities

### Activity 1

Ask FinanceGPT five finance-related questions.

Evaluate the clarity and accuracy of its responses.

### Activity 2

Upload an annual report and ask five document-specific
questions.

Check whether the retrieved passages support the answers.

### Activity 3

Experiment with chunk sizes:

- 400 characters
- 800 characters
- 1,200 characters

Compare the retrieved passages.

### Activity 4

Change the number of retrieved chunks.

Compare responses generated using:

- 1 retrieved chunk
- 3 retrieved chunks
- 5 retrieved chunks

### Activity 5

Compare OpenAI with Ollama, where available.

Evaluate:

- Response quality
- Response time
- Context utilization
- Factual consistency

---

## 💡 Future Enhancements

Potential extensions include:

- OCR support for scanned documents
- Multiple PDF uploads
- Persistent vector database
- FAISS or Chroma integration
- Financial table extraction
- Excel document analysis
- CSV-based financial data analysis
- Multi-document RAG
- Hybrid keyword and semantic retrieval
- Retrieval evaluation metrics
- Chat history export
- User-defined system prompts
- Financial ratio analysis from reports
- Automatic financial statement summarization
- RAG evaluation and hallucination testing

---

## 👨‍🏫 Intended Audience

- Undergraduate students
- Finance students
- Business students
- AI and Data Science students
- Faculty conducting AI workshops
- Participants exploring Generative AI in Finance

---

## 📜 License

This project is intended for educational use.
You may adapt it for academic workshops,
classroom demonstrations, and learning activities.

---

## 🌟 Project Theme

**Generative AI + Financial Literacy + Document Intelligence + RAG**

FinanceGPT demonstrates how an AI application can
move beyond general chatbot responses and retrieve
information from financial documents to generate
context-aware answers.
