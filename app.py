
# ============================================================
# FinanceGPT - AI Finance Tutor & Document Q&A
# ============================================================
# A beginner-friendly Streamlit application demonstrating:
# 1. AI-powered finance tutoring
# 2. PDF text extraction
# 3. Document chunking
# 4. Text embeddings
# 5. Semantic similarity search
# 6. Retrieval-Augmented Generation (RAG)
# 7. Source citations
#
# LLM providers:
#    - OpenAI API
#    - Ollama (local LLM)
#
# If no LLM is configured, the app can still retrieve relevant
# passages and display educational finance explanations.
# ============================================================

import os
import re
import io
import math
import requests
import streamlit as st
import pandas as pd
import plotly.express as px

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ------------------------------------------------------------
# 1. PAGE CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="FinanceGPT | AI Finance Tutor",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🤖 FinanceGPT")
st.caption(
    "Your AI-powered finance tutor and financial document assistant"
)


# ------------------------------------------------------------
# 2. APPLICATION STYLING
# ------------------------------------------------------------

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
.stMetric {
    background-color: white;
    padding: 12px;
    border-radius: 10px;
    border: 1px solid #e8edf3;
}
div[data-testid="stChatMessage"] {
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------
# 3. FINANCE KNOWLEDGE BASE
# ------------------------------------------------------------
# These explanations provide educational answers when no LLM
# is connected. Students can also explore these concepts using
# the buttons in the sidebar.
# ------------------------------------------------------------

FINANCE_KNOWLEDGE = {
    "mutual fund": {
        "definition": (
            "A mutual fund pools money from many investors and invests "
            "it in a portfolio of assets such as stocks, bonds, or "
            "money-market instruments."
        ),
        "example": (
            "Suppose 1,000 investors contribute ₹1,000 each. The fund "
            "collects ₹10 lakh and invests in a diversified portfolio. "
            "Each investor owns units representing their share."
        ),
        "key_points": [
            "Provides diversification.",
            "Managed by a fund manager in actively managed funds.",
            "Investors own fund units.",
            "Returns are not guaranteed.",
            "Fees and expenses affect returns."
        ]
    },

    "sharpe ratio": {
        "definition": (
            "The Sharpe ratio measures the excess return earned per unit "
            "of risk, where risk is commonly measured using standard "
            "deviation of returns."
        ),
        "example": (
            "If a portfolio returns 12%, the risk-free rate is 6%, "
            "and the portfolio's standard deviation is 10%, its Sharpe "
            "ratio is (12% - 6%) / 10% = 0.60."
        ),
        "key_points": [
            "Higher values generally indicate better risk-adjusted returns.",
            "It considers both return and volatility.",
            "It is useful when comparing portfolios.",
            "It does not capture every form of investment risk."
        ]
    },

    "inflation": {
        "definition": (
            "Inflation is the sustained increase in the general price "
            "level of goods and services over time. It reduces the "
            "purchasing power of money."
        ),
        "example": (
            "If a product costs ₹100 today and inflation is 5% annually, "
            "it may cost approximately ₹105 after one year."
        ),
        "key_points": [
            "Inflation reduces purchasing power.",
            "It affects savings and investment decisions.",
            "Central banks monitor inflation.",
            "Different products can experience different price changes."
        ]
    },

    "stocks and bonds": {
        "definition": (
            "Stocks represent ownership in a company, while bonds "
            "represent debt issued by a company or government."
        ),
        "example": (
            "Buying a company's stock makes you a shareholder. Buying "
            "its bond makes you a lender who may receive interest "
            "payments and principal repayment according to the bond terms."
        ),
        "key_points": [
            "Stocks may offer dividends and capital appreciation.",
            "Stocks generally have higher market risk.",
            "Bonds generally provide contractual interest payments.",
            "Bond prices can also fluctuate.",
            "Neither asset class is completely risk-free."
        ]
    },

    "compound interest": {
        "definition": (
            "Compound interest occurs when interest is earned on both "
            "the original investment and accumulated interest."
        ),
        "example": (
            "Invest ₹10,000 at 8% annually. After one year, the value "
            "is ₹10,800. After two years, it becomes ₹11,664 because "
            "the second year's interest is earned on ₹10,800."
        ),
        "key_points": [
            "Time can significantly increase wealth.",
            "Returns compound on previous returns.",
            "Compounding works for debt as well as investments.",
            "The rate of return is not guaranteed."
        ]
    },

    "risk": {
        "definition": (
            "Financial risk refers to the possibility that actual "
            "financial outcomes differ from expected outcomes, "
            "including the possibility of losses."
        ),
        "example": (
            "An investor expecting a 10% return may experience a "
            "20% decline during a market downturn."
        ),
        "key_points": [
            "Market risk affects investment prices.",
            "Credit risk concerns borrowers failing to repay.",
            "Liquidity risk concerns difficulty selling assets.",
            "Diversification can help reduce some risks."
        ]
    },

    "diversification": {
        "definition": (
            "Diversification means spreading investments across "
            "different assets, companies, sectors, or markets to "
            "reduce exposure to a single source of risk."
        ),
        "example": (
            "Instead of investing all your money in one company, "
            "you may invest across several companies and asset classes."
        ),
        "key_points": [
            "Reduces concentration risk.",
            "Does not eliminate all investment risk.",
            "Different assets may behave differently.",
            "Diversification is a risk-management technique."
        ]
    },

    "net worth": {
        "definition": (
            "Net worth is the difference between the total value "
            "of assets and total liabilities."
        ),
        "example": (
            "If your assets are ₹15 lakh and your liabilities are "
            "₹5 lakh, your net worth is ₹10 lakh."
        ),
        "key_points": [
            "Assets include cash, investments, and property.",
            "Liabilities include loans and other obligations.",
            "Net worth can be positive or negative.",
            "It provides a snapshot of financial position."
        ]
    },

    "time value of money": {
        "definition": (
            "The time value of money states that money available "
            "today is generally worth more than the same amount "
            "in the future because it can be invested and earn returns."
        ),
        "example": (
            "₹1,000 today invested at 10% annual return becomes "
            "₹1,100 after one year."
        ),
        "key_points": [
            "Money can earn returns over time.",
            "Inflation affects future purchasing power.",
            "It is central to loan and investment valuation.",
            "It is used in discounted cash flow analysis."
        ]
    },

    "credit score": {
        "definition": (
            "A credit score is a numerical indicator used by lenders "
            "to evaluate aspects of a borrower's creditworthiness."
        ),
        "example": (
            "A lender may consider a credit score, income, existing "
            "debt, employment, and repayment history when assessing "
            "a loan application."
        ),
        "key_points": [
            "Repayment history is important.",
            "Credit utilization may affect scores.",
            "Multiple lenders may use different scoring systems.",
            "A credit score does not guarantee loan approval."
        ]
    },

    "roi": {
        "definition": (
            "Return on Investment (ROI) measures the gain or loss "
            "relative to the amount invested."
        ),
        "example": (
            "If an investment of ₹10,000 grows to ₹12,000, the "
            "ROI is 20%, excluding additional costs."
        ),
        "key_points": [
            "Useful for evaluating investment performance.",
            "Does not inherently account for investment duration.",
            "Does not fully capture risk.",
            "Costs and taxes can affect realized ROI."
        ]
    },

    "p/e ratio": {
        "definition": (
            "The Price-to-Earnings ratio compares a company's share "
            "price with its earnings per share."
        ),
        "example": (
            "If a share price is ₹200 and earnings per share are "
            "₹10, the P/E ratio is 20."
        ),
        "key_points": [
            "It is a commonly used valuation metric.",
            "A high P/E is not automatically overvaluation.",
            "Comparison with similar companies can be useful.",
            "Earnings quality and growth matter."
        ]
    }
}


# ------------------------------------------------------------
# 4. HELPER FUNCTIONS
# ------------------------------------------------------------

def normalize_text(text):
    """Clean whitespace from text."""
    return re.sub(r"\s+", " ", str(text)).strip()


def format_currency(value, currency="₹"):
    """Format numeric values into a readable currency string."""
    try:
        return f"{currency}{value:,.2f}"
    except Exception:
        return f"{currency}{value}"


def find_finance_concept(question):
    """Find a finance concept relevant to the question."""

    question_lower = question.lower()

    # Longer terms are tested first.
    terms = sorted(
        FINANCE_KNOWLEDGE.keys(),
        key=len,
        reverse=True
    )

    for term in terms:
        if term in question_lower:
            return term

    # Additional common phrase matching.
    if "stock" in question_lower and "bond" in question_lower:
        return "stocks and bonds"

    if "share" in question_lower and "bond" in question_lower:
        return "stocks and bonds"

    if "risk adjusted" in question_lower:
        return "sharpe ratio"

    if "purchasing power" in question_lower:
        return "inflation"

    if "interest on interest" in question_lower:
        return "compound interest"

    if "assets" in question_lower and "liabilities" in question_lower:
        return "net worth"

    return None


def get_basic_finance_answer(question):
    """Generate a simple educational answer from the glossary."""

    concept = find_finance_concept(question)

    if concept is None:
        return (
            "I don't have a specific glossary explanation for this "
            "question yet. Configure an AI model in the sidebar for "
            "more flexible finance tutoring, or upload a financial "
            "document to ask document-specific questions."
        )

    data = FINANCE_KNOWLEDGE[concept]

    answer = f"### {concept.title()}\n\n"
    answer += f"**Explanation:** {data['definition']}\n\n"
    answer += f"**Example:** {data['example']}\n\n"
    answer += "**Key points:**\n"

    for point in data["key_points"]:
        answer += f"- {point}\n"

    return answer


# ------------------------------------------------------------
# 5. PDF TEXT EXTRACTION
# ------------------------------------------------------------

def extract_pdf_text(uploaded_file):
    """
    Extract text from an uploaded PDF.

    Returns a list of page dictionaries:
    [{"page": 1, "text": "..."}]
    """

    try:
        pdf_bytes = uploaded_file.getvalue()
        reader = PdfReader(io.BytesIO(pdf_bytes))

        pages = []

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""

            text = normalize_text(text)

            if text:
                pages.append({
                    "page": page_number,
                    "text": text
                })

        return pages

    except Exception as error:
        st.error(f"Could not read PDF: {error}")
        return []


# ------------------------------------------------------------
# 6. TEXT CHUNKING
# ------------------------------------------------------------

def chunk_document(
    pages,
    chunk_size=800,
    overlap=150
):
    """
    Split extracted text into manageable chunks.

    Chunk size and overlap are measured in approximate characters.

    Each chunk retains its source page number.
    """

    chunks = []

    for page in pages:

        text = page["text"]
        page_number = page["page"]

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page": page_number,
                    "chunk_id": len(chunks) + 1
                })

            if end >= len(text):
                break

            start = end - overlap

    return chunks


# ------------------------------------------------------------
# 7. EMBEDDING MODEL
# ------------------------------------------------------------
# Sentence Transformers converts text into numeric vectors.
# Semantically similar text tends to have similar vectors.
# The model is downloaded once and cached by Streamlit.
# ------------------------------------------------------------

@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model(model_name):
    return SentenceTransformer(model_name)


def create_embeddings(texts, model):
    """Convert text chunks into embedding vectors."""

    embeddings = model.encode(
        texts,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings


# ------------------------------------------------------------
# 8. RETRIEVAL
# ------------------------------------------------------------

def retrieve_relevant_chunks(
    question,
    chunks,
    embeddings,
    model,
    top_k=4
):
    """
    Retrieve the most relevant document chunks using cosine similarity.
    """

    if not chunks or embeddings is None:
        return []

    question_embedding = create_embeddings(
        [question],
        model
    )

    similarities = cosine_similarity(
        question_embedding,
        embeddings
    )[0]

    ranked_indices = similarities.argsort()[::-1][:top_k]

    results = []

    for index in ranked_indices:

        results.append({
            "text": chunks[index]["text"],
            "page": chunks[index]["page"],
            "chunk_id": chunks[index]["chunk_id"],
            "similarity": float(similarities[index])
        })

    return results


# ------------------------------------------------------------
# 9. PROMPT CONSTRUCTION
# ------------------------------------------------------------

def build_rag_prompt(question, retrieved_chunks):

    context = "\n\n".join([
        f"[Source: Page {chunk.get('page', 'Unknown')}]\n"
        f"{chunk.get('text', '')}"
        for chunk in retrieved_chunks
    ])

    prompt = f"""
You are FinanceGPT, a document-grounded financial analysis assistant.

IMPORTANT RULES:

1. Answer the user's question using ONLY the information contained
   in the retrieved context from the uploaded document.

2. The uploaded document is the sole source of factual information
   for document-specific questions.

3. Do not introduce facts, financial figures, assumptions,
   examples, or explanations from your general knowledge.

4. If the answer is not available in the retrieved context,
   clearly respond:
   "I could not find this information in the uploaded document."

5. Never invent financial values, projections, ratios, costs,
   revenues, loan amounts, or assumptions.

6. If figures refer to different years, clearly identify the
   corresponding year.

7. Preserve the units used in the document, such as ₹ lakh,
   percentage, kg per day, or kg per year.

8. When answering numerical questions, identify the relevant
   figure and, where possible, cite the page number.

9. If the question is unrelated to the uploaded document,
   politely inform the user that you can answer questions
   related to the uploaded document only in Document Q&A mode.

10. Do not assume missing information.

RETRIEVED DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""

    return prompt

# ------------------------------------------------------------
# 10. OPENAI MODEL
# ------------------------------------------------------------

def ask_openai(
    question,
    retrieved_chunks,
    api_key,
    model_name,
    system_prompt=None
):
    """Generate an answer using the OpenAI API."""

    try:

        from openai import OpenAI

        client = OpenAI(api_key=api_key)

        context = ""

        if retrieved_chunks:

            for i, chunk in enumerate(
                retrieved_chunks,
                start=1
            ):

                context += (
                    f"\n\nSource {i} (Page {chunk['page']}):\n"
                    f"{chunk['text']}"
                )

        if system_prompt is None:

            system_prompt = """
You are FinanceGPT, a friendly AI finance tutor.

Explain financial concepts in simple language.
Use examples, formulas, and analogies where appropriate.

For document questions:
- Use the supplied document excerpts.
- Do not fabricate numbers or facts.
- Say when information is unavailable.
- Mention source page numbers.
- Clearly separate facts from interpretations.

You are an educational assistant, not a financial advisor.
Do not provide personalized investment advice.
"""

        user_prompt = question

        if context:

            user_prompt = f"""
DOCUMENT CONTEXT:
{context}

QUESTION:
{question}

Answer using the document context whenever relevant.
If the information is missing, say so.
"""

        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            temperature=0.3
        )

        return response.choices[0].message.content

    except Exception as error:

        return (
            f"OpenAI request failed: {error}\n\n"
            "Check your API key, model name, account access, "
            "and internet connection."
        )


# ------------------------------------------------------------
# 11. OLLAMA LOCAL MODEL
# ------------------------------------------------------------

def ask_ollama(
    question,
    retrieved_chunks,
    model_name,
    ollama_url
):
    """
    Generate an answer using a local Ollama model.

    Ollama must be installed and running locally.
    """

    context = ""

    if retrieved_chunks:

        for i, chunk in enumerate(
            retrieved_chunks,
            start=1
        ):

            context += (
                f"\n\nSource {i} (Page {chunk['page']}):\n"
                f"{chunk['text']}"
            )

    prompt = f"""
You are FinanceGPT, an educational finance tutor.

Explain financial concepts in simple language.
Use examples where appropriate.

When document excerpts are provided:
- Use them as your primary source.
- Do not invent financial figures.
- Mention source pages.
- Say if the answer is not found in the excerpts.

Do not provide personalized financial advice.

DOCUMENT CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    try:

        response = requests.post(
            f"{ollama_url.rstrip('/')}/api/generate",
            json={
                "model": model_name,
                "prompt": prompt,
                "stream": False
            },
            timeout=180
        )

        response.raise_for_status()

        return response.json().get(
            "response",
            "No response was returned by Ollama."
        )

    except requests.exceptions.ConnectionError:

        return (
            "Could not connect to Ollama. Ensure Ollama is installed, "
            "running, and the model has been downloaded."
        )

    except Exception as error:

        return f"Ollama error: {error}"


# ------------------------------------------------------------
# 12. LLM ROUTER
# ------------------------------------------------------------

def generate_answer(
    question,
    retrieved_chunks,
    provider,
    api_key,
    openai_model,
    ollama_model,
    ollama_url
):
    """Route the question to the selected language model."""

    if provider == "OpenAI":

        if not api_key:

            return (
                "Please enter your OpenAI API key in the sidebar "
                "to enable AI-generated answers.\n\n"
                "You can still use document retrieval and the "
                "Finance Concept Explorer without an API key."
            )

        return ask_openai(
            question=question,
            retrieved_chunks=retrieved_chunks,
            api_key=api_key,
            model_name=openai_model
        )

    elif provider == "Ollama":

        return ask_ollama(
            question=question,
            retrieved_chunks=retrieved_chunks,
            model_name=ollama_model,
            ollama_url=ollama_url
        )

    else:

        if retrieved_chunks:

            response = (
                "### Retrieved Document Information\n\n"
                "No generative AI model is configured. Below are "
                "the most relevant passages retrieved from your PDF.\n\n"
            )

            for chunk in retrieved_chunks:

                response += (
                    f"**Page {chunk['page']} "
                    f"(Similarity: {chunk['similarity']:.3f})**\n\n"
                    f"{chunk['text']}\n\n---\n\n"
                )

            return response

        return get_basic_finance_answer(question)


# ------------------------------------------------------------
# 13. SESSION STATE
# ------------------------------------------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "document_chunks" not in st.session_state:
    st.session_state.document_chunks = []

if "document_embeddings" not in st.session_state:
    st.session_state.document_embeddings = None

if "document_name" not in st.session_state:
    st.session_state.document_name = None

if "document_pages" not in st.session_state:
    st.session_state.document_pages = 0

if "document_ready" not in st.session_state:
    st.session_state.document_ready = False


# ------------------------------------------------------------
# 14. SIDEBAR - AI CONFIGURATION
# ------------------------------------------------------------

st.sidebar.header("⚙️ AI Configuration")

provider = st.sidebar.selectbox(
    "Choose AI Provider",
    [
        "OpenAI",
        "Ollama",
        "Retrieval / Glossary Only"
    ],
    help="Choose how FinanceGPT generates answers."
)

api_key = ""

openai_model = "gpt-4o-mini"
ollama_model = "llama3.1"
ollama_url = "http://localhost:11434"

if provider == "OpenAI":

    api_key = st.sidebar.text_input(
        "OpenAI API Key",
        type="password",
        value=os.getenv("OPENAI_API_KEY", ""),
        help="Your API key is used to generate answers."
    )

    openai_model = st.sidebar.text_input(
        "OpenAI Model",
        value="gpt-4o-mini"
    )

elif provider == "Ollama":

    ollama_model = st.sidebar.text_input(
        "Ollama Model",
        value="llama3.1"
    )

    ollama_url = st.sidebar.text_input(
        "Ollama URL",
        value="http://localhost:11434"
    )

    st.sidebar.caption(
        "Ollama runs the selected language model on your computer."
    )

else:

    st.sidebar.info(
        "No external LLM is used. Document retrieval and "
        "the built-in finance glossary remain available."
    )


# ------------------------------------------------------------
# 15. SIDEBAR - DOCUMENT SETTINGS
# ------------------------------------------------------------

st.sidebar.divider()
st.sidebar.header("📚 Document Settings")

embedding_model_name = st.sidebar.selectbox(
    "Embedding Model",
    [
        "all-MiniLM-L6-v2",
        "all-mpnet-base-v2"
    ],
    index=0,
    help=(
        "The embedding model converts document passages "
        "and questions into numerical vectors."
    )
)

chunk_size = st.sidebar.slider(
    "Chunk Size (characters)",
    min_value=300,
    max_value=1500,
    value=800,
    step=100
)

chunk_overlap = st.sidebar.slider(
    "Chunk Overlap (characters)",
    min_value=0,
    max_value=300,
    value=150,
    step=50
)

top_k = st.sidebar.slider(
    "Retrieved Chunks",
    min_value=1,
    max_value=8,
    value=4
)


# ------------------------------------------------------------
# 16. DOCUMENT UPLOAD
# ------------------------------------------------------------

st.sidebar.divider()
st.sidebar.header("📄 Upload Financial Document")

uploaded_pdf = st.sidebar.file_uploader(
    "Upload a PDF document",
    type=["pdf"],
    help=(
        "Upload an annual report, textbook chapter, "
        "financial report, or RBI publication."
    )
)

process_document = st.sidebar.button(
    "🔍 Process Document",
    type="primary",
    use_container_width=True
)


# ------------------------------------------------------------
# 17. PROCESS DOCUMENT
# ------------------------------------------------------------

if process_document:

    if uploaded_pdf is None:

        st.sidebar.warning("Please upload a PDF first.")

    else:

        with st.spinner(
            "Extracting text, creating chunks, "
            "and generating embeddings..."
        ):

            pages = extract_pdf_text(uploaded_pdf)

            if not pages:

                st.sidebar.error(
                    "No extractable text was found. "
                    "The PDF may be scanned or image-based."
                )

            else:

                chunks = chunk_document(
                    pages,
                    chunk_size=chunk_size,
                    overlap=chunk_overlap
                )

                try:

                    embedding_model = load_embedding_model(
                        embedding_model_name
                    )

                    texts = [
                        chunk["text"]
                        for chunk in chunks
                    ]

                    embeddings = create_embeddings(
                        texts,
                        embedding_model
                    )

                    st.session_state.document_chunks = chunks
                    st.session_state.document_embeddings = embeddings
                    st.session_state.document_name = uploaded_pdf.name
                    st.session_state.document_pages = len(pages)
                    st.session_state.document_ready = True

                    st.session_state.chat_history = []

                    st.sidebar.success(
                        "Document processed successfully!"
                    )

                except Exception as error:

                    st.sidebar.error(
                        f"Embedding generation failed: {error}"
                    )


# ------------------------------------------------------------
# 18. MAIN PAGE NAVIGATION
# ------------------------------------------------------------

page = st.sidebar.radio(
    "Navigation",
    [
        "💬 AI Finance Tutor",
        "📄 Document Q&A",
        "📘 Finance Concept Explorer",
        "🧠 How RAG Works",
        "📊 RAG Analytics"
    ]
)


# ------------------------------------------------------------
# 19. DOCUMENT STATUS
# ------------------------------------------------------------

if st.session_state.document_ready:

    st.success(
        f"📄 Active document: **{st.session_state.document_name}**"
    )

    status_col1, status_col2, status_col3 = st.columns(3)

    status_col1.metric(
        "PDF Pages",
        st.session_state.document_pages
    )

    status_col2.metric(
        "Text Chunks",
        len(st.session_state.document_chunks)
    )

    status_col3.metric(
        "Document Status",
        "Ready"
    )


# ------------------------------------------------------------
# 20. AI FINANCE TUTOR
# ------------------------------------------------------------

if page == "💬 AI Finance Tutor":

    st.header("💬 AI Finance Tutor")

    st.markdown("""
    Ask FinanceGPT about financial concepts, investments,
    banking, markets, financial ratios, and personal finance.

    Examples:
    - What is a mutual fund?
    - Explain the Sharpe ratio.
    - What is inflation?
    - Difference between stocks and bonds?
    - Explain compound interest with an example.
    """)

    sample_questions = [
        "What is a mutual fund?",
        "Explain the Sharpe ratio.",
        "What is inflation?",
        "Difference between stocks and bonds?",
        "Explain compound interest with an example.",
        "What is diversification?",
        "Explain the time value of money."
    ]

    st.subheader("💡 Try a Sample Question")

    sample_cols = st.columns(2)

    selected_question = None

    for i, question in enumerate(sample_questions):

        with sample_cols[i % 2]:

            if st.button(
                question,
                key=f"sample_{i}",
                use_container_width=True
            ):

                selected_question = question

    if selected_question:

        st.session_state.pending_question = selected_question

    # Display previous messages.

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("sources"):

                with st.expander("📚 View Retrieved Sources"):

                    for source in message["sources"]:

                        st.markdown(
                            f"**Page {source['page']} | "
                            f"Similarity {source['similarity']:.3f}**"
                        )

                        st.write(source["text"])

    question = st.chat_input(
        "Ask a financial question..."
    )

    if "pending_question" in st.session_state:

        question = st.session_state.pending_question

        del st.session_state.pending_question

    if question:

        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):

            st.markdown(question)

        retrieved_chunks = []

        if st.session_state.document_ready:

            model = load_embedding_model(
                embedding_model_name
            )

            retrieved_chunks = retrieve_relevant_chunks(
                question,
                st.session_state.document_chunks,
                st.session_state.document_embeddings,
                model,
                top_k
            )

        with st.chat_message("assistant"):

            with st.spinner("FinanceGPT is thinking..."):

                answer = generate_answer(
                    question=question,
                    retrieved_chunks=retrieved_chunks,
                    provider=provider,
                    api_key=api_key,
                    openai_model=openai_model,
                    ollama_model=ollama_model,
                    ollama_url=ollama_url
                )

            st.markdown(answer)

            if retrieved_chunks:

                with st.expander("📚 View Retrieved Sources"):

                    for source in retrieved_chunks:

                        st.markdown(
                            f"**Page {source['page']} | "
                            f"Similarity {source['similarity']:.3f}**"
                        )

                        st.write(source["text"])

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "sources": retrieved_chunks
        })


# ------------------------------------------------------------
# 21. DOCUMENT Q&A
# ------------------------------------------------------------

elif page == "📄 Document Q&A":

    st.header("📄 Ask Questions About Your Financial Document")

    st.markdown("""
    Upload and process a financial PDF using the sidebar.
    Ask questions about the contents of the document.
    FinanceGPT retrieves relevant passages and uses them
    to formulate a contextual response.
    """)

    if not st.session_state.document_ready:

        st.info(
            "Upload a PDF and click **Process Document** "
            "in the sidebar to begin."
        )

    else:

        st.subheader("Document Information")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Document",
            st.session_state.document_name
        )

        col2.metric(
            "Pages",
            st.session_state.document_pages
        )

        col3.metric(
            "Chunks",
            len(st.session_state.document_chunks)
        )

        document_questions = [
            "What are the key findings of this report?",
            "What is the company's revenue?",
            "What are the major financial risks?",
            "Summarize the document.",
            "What are the major expenses?",
            "What are the future growth opportunities?"
        ]

        st.subheader("Suggested Document Questions")

        question_cols = st.columns(2)

        selected_document_question = None

        for i, q in enumerate(document_questions):

            with question_cols[i % 2]:

                if st.button(
                    q,
                    key=f"docq_{i}",
                    use_container_width=True
                ):

                    selected_document_question = q

        if selected_document_question:

            st.session_state.document_pending_question = (
                selected_document_question
            )

        doc_question = st.text_input(
            "Enter your document question",
            placeholder=(
                "e.g., What was the company's revenue in FY2025?"
            )
        )

        ask_button = st.button(
            "🔎 Ask FinanceGPT",
            type="primary"
        )

        if "document_pending_question" in st.session_state:

            doc_question = (
                st.session_state.document_pending_question
            )

            del st.session_state.document_pending_question

            ask_button = True

        if ask_button and doc_question:

            with st.spinner(
                "Searching document and generating answer..."
            ):

                model = load_embedding_model(
                    embedding_model_name
                )

                retrieved_chunks = retrieve_relevant_chunks(
                    doc_question,
                    st.session_state.document_chunks,
                    st.session_state.document_embeddings,
                    model,
                    top_k
                )

                answer = generate_answer(
                    question=doc_question,
                    retrieved_chunks=retrieved_chunks,
                    provider=provider,
                    api_key=api_key,
                    openai_model=openai_model,
                    ollama_model=ollama_model,
                    ollama_url=ollama_url
                )

            st.markdown("## 📝 Answer")

            st.markdown(answer)

            st.markdown("---")

            st.subheader("📚 Source Evidence")

            for i, source in enumerate(
                retrieved_chunks,
                start=1
            ):

                with st.expander(
                    f"Source {i} | Page {source['page']} | "
                    f"Similarity {source['similarity']:.3f}"
                ):

                    st.write(source["text"])

                    st.progress(
                        min(
                            max(source["similarity"], 0.0),
                            1.0
                        )
                    )


# ------------------------------------------------------------
# 22. FINANCE CONCEPT EXPLORER
# ------------------------------------------------------------

elif page == "📘 Finance Concept Explorer":

    st.header("📘 Finance Concept Explorer")

    st.markdown("""
    Explore commonly used financial concepts and metrics.
    This section is designed for students with little or no
    prior knowledge of finance.
    """)

    selected_concept = st.selectbox(
        "Choose a Financial Concept",
        list(FINANCE_KNOWLEDGE.keys()),
        format_func=lambda x: x.title()
    )

    concept_data = FINANCE_KNOWLEDGE[selected_concept]

    st.subheader(selected_concept.title())

    st.markdown(
        f"### 📖 Explanation\n{concept_data['definition']}"
    )

    st.markdown(
        f"### 💡 Example\n{concept_data['example']}"
    )

    st.markdown("### 🔑 Key Points")

    for point in concept_data["key_points"]:

        st.markdown(f"- {point}")

    st.divider()

    if selected_concept == "compound interest":

        st.subheader("📈 Compound Interest Calculator")

        c1, c2, c3 = st.columns(3)

        principal = c1.number_input(
            "Initial Investment",
            min_value=0.0,
            value=10000.0,
            step=1000.0
        )

        annual_rate = c2.slider(
            "Annual Return (%)",
            min_value=0.0,
            max_value=30.0,
            value=8.0
        )

        years = c3.slider(
            "Investment Period (Years)",
            min_value=1,
            max_value=40,
            value=10
        )

        future_value = principal * (
            1 + annual_rate / 100
        ) ** years

        total_gain = future_value - principal

        metric1, metric2, metric3 = st.columns(3)

        metric1.metric(
            "Future Value",
            format_currency(future_value)
        )

        metric2.metric(
            "Investment Gain",
            format_currency(total_gain)
        )

        metric3.metric(
            "Total Growth",
            f"{(future_value / principal - 1) * 100:.2f}%"
            if principal > 0 else "N/A"
        )

        projection = []

        for year in range(years + 1):

            value = principal * (
                1 + annual_rate / 100
            ) ** year

            projection.append({
                "Year": year,
                "Investment Value": value
            })

        projection_df = pd.DataFrame(projection)

        fig = px.line(
            projection_df,
            x="Year",
            y="Investment Value",
            markers=True,
            title="Compound Investment Growth",
            labels={
                "Investment Value": "Portfolio Value"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Illustrative calculation only. Actual investment "
            "returns are not guaranteed."
        )

    elif selected_concept == "sharpe ratio":

        st.subheader("📊 Sharpe Ratio Calculator")

        c1, c2, c3 = st.columns(3)

        portfolio_return = c1.number_input(
            "Portfolio Return (%)",
            value=12.0,
            step=0.5
        )

        risk_free_rate = c2.number_input(
            "Risk-Free Rate (%)",
            value=6.0,
            step=0.5
        )

        volatility = c3.number_input(
            "Portfolio Volatility (%)",
            min_value=0.1,
            value=10.0,
            step=0.5
        )

        sharpe = (
            portfolio_return - risk_free_rate
        ) / volatility

        st.metric(
            "Sharpe Ratio",
            f"{sharpe:.3f}"
        )

        st.info(
            "The Sharpe ratio measures excess return per unit "
            "of volatility. Interpretation depends on the period, "
            "frequency, and assumptions used."
        )

    elif selected_concept == "roi":

        st.subheader("📊 ROI Calculator")

        investment = st.number_input(
            "Initial Investment",
            min_value=0.0,
            value=10000.0
        )

        final_value = st.number_input(
            "Final Value",
            min_value=0.0,
            value=12000.0
        )

        roi = (
            (final_value - investment) / investment * 100
            if investment > 0 else 0
        )

        st.metric(
            "Return on Investment",
            f"{roi:.2f}%"
        )


# ------------------------------------------------------------
# 23. HOW RAG WORKS
# ------------------------------------------------------------

elif page == "🧠 How RAG Works":

    st.header("🧠 How Retrieval-Augmented Generation Works")

    st.markdown("""
    **Retrieval-Augmented Generation (RAG)** is an AI technique
    that combines information retrieval with generative AI.

    Rather than relying only on the LLM's pretrained knowledge,
    RAG retrieves relevant information from an external knowledge
    source and provides that information to the model as context.
    """)

    rag_steps = [
        {
            "Step": 1,
            "Stage": "Document Upload",
            "Description": (
                "The user uploads a PDF such as an annual report, "
                "financial textbook, or central bank publication."
            )
        },
        {
            "Step": 2,
            "Stage": "Text Extraction",
            "Description": (
                "Text is extracted from the PDF pages using a PDF parser."
            )
        },
        {
            "Step": 3,
            "Stage": "Chunking",
            "Description": (
                "Long documents are divided into smaller text segments "
                "with overlapping content."
            )
        },
        {
            "Step": 4,
            "Stage": "Embedding Generation",
            "Description": (
                "An embedding model converts text segments into numerical "
                "vectors representing their semantic meaning."
            )
        },
        {
            "Step": 5,
            "Stage": "Question Embedding",
            "Description": (
                "The user's question is also converted into an embedding."
            )
        },
        {
            "Step": 6,
            "Stage": "Retrieval",
            "Description": (
                "Similarity search identifies document chunks most "
                "relevant to the question."
            )
        },
        {
            "Step": 7,
            "Stage": "Prompt Construction",
            "Description": (
                "The retrieved passages and user question are combined "
                "into a prompt."
            )
        },
        {
            "Step": 8,
            "Stage": "LLM Generation",
            "Description": (
                "The language model uses the context to generate "
                "a natural-language response."
            )
        },
        {
            "Step": 9,
            "Stage": "Answer and Sources",
            "Description": (
                "The application displays the answer and the passages "
                "used as supporting evidence."
            )
        }
    ]

    rag_df = pd.DataFrame(rag_steps)

    st.dataframe(
        rag_df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("🔄 RAG Workflow")

    workflow = [
        "PDF Document",
        "Text Extraction",
        "Chunking",
        "Embedding",
        "Retrieval",
        "LLM",
        "Answer"
    ]

    for i, stage in enumerate(workflow):

        st.markdown(
            f"**{i + 1}. {stage}**"
        )

        if i < len(workflow) - 1:

            st.markdown("⬇️")

    st.subheader("Why use RAG in Finance?")

    st.markdown("""
    - Financial information is frequently updated.
    - Annual reports contain company-specific facts.
    - A general LLM may not know the latest financial figures.
    - RAG allows users to query their own documents.
    - Retrieved sources improve transparency.
    - The system can answer using a selected document.
    """)

    st.warning(
        "RAG reduces reliance on unsupported model knowledge "
        "but does not guarantee factual accuracy. Retrieval quality, "
        "document quality, and model behavior still matter."
    )


# ------------------------------------------------------------
# 24. RAG ANALYTICS
# ------------------------------------------------------------

elif page == "📊 RAG Analytics":

    st.header("📊 Document and Retrieval Analytics")

    if not st.session_state.document_ready:

        st.info(
            "Upload and process a PDF document to view analytics."
        )

    else:

        chunks = st.session_state.document_chunks

        chunk_df = pd.DataFrame(chunks)

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Document Pages",
            st.session_state.document_pages
        )

        col2.metric(
            "Total Chunks",
            len(chunks)
        )

        col3.metric(
            "Average Chunk Length",
            round(
                chunk_df["text"].str.len().mean(),
                0
            )
        )

        st.subheader("Chunks by Page")

        page_chunk_counts = (
            chunk_df.groupby("page")
            .size()
            .reset_index(name="Chunks")
        )

        fig = px.bar(
            page_chunk_counts,
            x="page",
            y="Chunks",
            title="Number of Chunks per PDF Page",
            labels={
                "page": "PDF Page",
                "Chunks": "Number of Chunks"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Chunk Length Distribution")

        chunk_df["Length"] = chunk_df["text"].str.len()

        fig = px.histogram(
            chunk_df,
            x="Length",
            nbins=20,
            title="Distribution of Chunk Character Lengths"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Chunk Explorer")

        selected_chunk = st.selectbox(
            "Select a chunk",
            chunk_df["chunk_id"].tolist()
        )

        selected_chunk_data = chunk_df[
            chunk_df["chunk_id"] == selected_chunk
        ].iloc[0]

        st.write(
            f"**Page:** {selected_chunk_data['page']}"
        )

        st.write(
            selected_chunk_data["text"]
        )

        st.download_button(
            "Download Extracted Chunks as CSV",
            data=chunk_df.to_csv(index=False),
            file_name="financegpt_document_chunks.csv",
            mime="text/csv"
        )


# ------------------------------------------------------------
# 25. FOOTER
# ------------------------------------------------------------

st.divider()

st.markdown("""
### 🎓 FinanceGPT — Generative AI in Finance Workshop

This application demonstrates finance education, document
processing, semantic search, embeddings, and Retrieval-Augmented
Generation using a Streamlit interface.

**Educational disclaimer:** FinanceGPT is an educational tool.
Its responses may contain errors and should not be considered
investment, tax, legal, or financial advice.
""")

st.caption(
    "Workshop demonstration | FinanceGPT | "
    "AI + Financial Literacy + RAG"
)
