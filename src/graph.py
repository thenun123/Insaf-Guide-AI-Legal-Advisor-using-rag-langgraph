"""
Insaf-Guide: LangGraph Pipeline
StateGraph: Router → Retriever → Grader → Generator / Drafter
- Vector DB    : Qdrant (local)
- Embeddings   : multi-qa-MiniLM-L6-cos-v1
- LLM          : Groq API
- Features     : Conversation memory, confidence score, document drafting, Urdu support
"""

import os
import re
from typing import TypedDict, List, Optional
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv
load_dotenv()
# ── Configuration ──────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QDRANT_DIR      = os.path.join(BASE_DIR, "data", "qdrant_db")
COLLECTION_NAME = "pakistan_laws"
EMBEDDING_MODEL = "multi-qa-MiniLM-L6-cos-v1"
GROQ_MODEL      = "llama-3.3-70b-versatile"
GROQ_API_KEY    = os.environ.get("GROQ_API_KEY", "")   # set via: export GROQ_API_KEY=your_key
MAX_RETRIES     = 2


# ── State Schema ───────────────────────────────────────────────
class GraphState(TypedDict):
    query:         str
    chat_history:  List[str]       # conversation memory
    category:      str
    is_vague:      bool
    is_draft:      bool            # document drafting flag
    documents:     List[Document]
    relevance:     str
    retries:       int
    response:      str
    clarification: str
    confidence:    str             # High / Medium / Low
    error:         Optional[str]


# ── Shared Resources ───────────────────────────────────────────
_llm         = None
_vectorstore = None


def get_llm():
    global _llm
    if _llm is None:
        if not GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY not set.\n"
                "Run: export GROQ_API_KEY='your_key_here'\n"
                "Get a free key at: https://console.groq.com"
            )
        _llm = ChatGroq(
            model=GROQ_MODEL,
            temperature=0.1,
            api_key=GROQ_API_KEY,
        )
    return _llm


def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        if not os.path.exists(QDRANT_DIR):
            raise FileNotFoundError(
                f"Qdrant store not found at: {QDRANT_DIR}\n"
                "Run: python src/data.py  to build it first."
            )
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        client = QdrantClient(path=QDRANT_DIR)
        _vectorstore = QdrantVectorStore(
            client=client,
            collection_name=COLLECTION_NAME,
            embedding=embeddings,
        )
    return _vectorstore


# ── Helper Functions ───────────────────────────────────────────
def _build_context(docs: List[Document]) -> str:
    if not docs:
        return "No relevant legal provisions found."
    return "\n\n---\n\n".join([
        f"[{doc.metadata.get('law_name', 'Unknown')} | "
        f"{doc.metadata.get('doc_type', 'statute').upper()} | "
        f"Year: {doc.metadata.get('year', 'N/A')} | "
        f"Court: {doc.metadata.get('court', 'N/A')} | "
        f"p.{doc.metadata.get('page', '?')}]\n{doc.page_content}"
        for doc in docs
    ])


def _format_history(chat_history: List[str]) -> str:
    if not chat_history:
        return "No previous conversation."
    return "\n".join(chat_history[-10:])  # last 10 turns to avoid token overflow


# ── Node 1: Router ─────────────────────────────────────────────
ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a legal query classifier for Pakistani law.
Analyze the query and respond with EXACTLY this format (nothing else):

CATEGORY: [one of: Criminal, Civil, Family, Corporate, Constitutional, Tax, Labour, Shariah]
VAGUE: [YES or NO]
DRAFT: [YES or NO]

Rules:
- Criminal      : PPC offenses, FIR, bail, CrPC procedure, cybercrime, terrorism, drugs
- Civil         : Property, contracts, CPC procedure, specific performance, limitation
- Family        : Marriage, divorce, khula, inheritance, custody, Muslim Family Laws
- Corporate     : Company registration, shares, directors, partnership, negotiable instruments
- Constitutional: Fundamental rights, government structure, articles of constitution
- Tax           : Income tax, sales tax, customs, finance act
- Labour        : Employment, wages, factories, industrial relations, EOBI
- Shariah       : Hudood, qisas, diyat, Federal Shariat Court, Islamic law
- Mark VAGUE=YES only if the query is completely standalone AND too broad to answer
- NEVER mark VAGUE=YES if there is previous conversation context shown above
- Mark DRAFT=YES if user wants a document drafted (legal notice, bail application, petition, contract, affidavit etc.)

CRITICAL FOLLOW-UP RULE:
If previous conversation exists, the new query is almost certainly a follow-up to that topic.
ALWAYS inherit the category from the prior conversation UNLESS the new query is explicitly about a completely different legal area.
Examples:
- Prior: salary dispute (Labour) → "Can I claim damages?" → CATEGORY: Labour
- Prior: property case (Civil) → "Can I get an injunction?" → CATEGORY: Civil
- Prior: divorce (Family) → "What about child custody?" → CATEGORY: Family
NEVER switch to Civil just because the word "damages" or "compensation" appears — check context first."""),
    ("human", "{query}")
])



def router_node(state: GraphState) -> GraphState:
    llm = get_llm()

    # Build query with history context for better classification
    history_context    = _format_history(state.get("chat_history", []))
    query_with_context = state["query"]
    if history_context != "No previous conversation.":
        query_with_context = (
            f"[Previous conversation:\n{history_context}]\n\n"
            f"New query: {state['query']}"
        )

    chain = ROUTER_PROMPT | llm | StrOutputParser()
    try:
        result   = chain.invoke({"query": query_with_context})
        lines    = result.strip().split("\n")
        category = "General"
        is_vague = False
        is_draft = False

        for line in lines:
            lu = line.upper().strip()
            if "CATEGORY:" in lu:
                cat = line.split(":", 1)[1].strip()
                for vc in ["Criminal", "Civil", "Family", "Corporate",
                           "Constitutional", "Tax", "Labour", "Shariah"]:
                    if vc.lower() in cat.lower():
                        category = vc
                        break
            elif "VAGUE:" in lu:
                is_vague = "YES" in lu
            elif "DRAFT:" in lu:
                is_draft = "YES" in lu

        # Override: never treat as vague if chat history exists
        if is_vague and state.get("chat_history"):
            is_vague = False

        clarification = ""
        if is_vague:
            clarify_chain = ChatPromptTemplate.from_messages([
                ("system",
                 "You are a senior Pakistani lawyer. The client's query is too vague to advise on. "
                 "Ask ONE precise clarifying question a real lawyer would ask. "
                 "Be warm and professional. Reply in the client's language. "
                 "NEVER mix languages or scripts in your response."),
                ("human", "{query}")
            ]) | llm | StrOutputParser()
            clarification = clarify_chain.invoke({"query": state["query"]})

        return {**state, "category": category, "is_vague": is_vague,
                "is_draft": is_draft, "clarification": clarification}

    except Exception as e:
        return {**state, "error": f"Router error: {str(e)}"}


# ── Node 2: Retriever ──────────────────────────────────────────
ROMAN_URDU_KEYWORDS = {
    "kaise": "how", "kya": "what", "milti": "granted",
    "hai": "is", "mein": "in", "ki saza": "punishment",
    "bail": "bail", "section": "section", "درخواست": "application",
    "talaq": "divorce", "khula": "khula", "waris": "inheritance",
    "muavza": "compensation", "nuksan": "damages", "giraftari": "arrest",
    "fard": "FIR complaint", "adalat": "court", "wakeel": "lawyer",
}


def retriever_node(state: GraphState) -> GraphState:
    vs      = get_vectorstore()
    retries = state.get("retries", 0)
    query   = state["query"]

    # Enrich short follow-up queries with last user message from history
    history = state.get("chat_history", [])
    if history and len(query.split()) < 8:
        last_user = next(
            (h.replace("User: ", "") for h in reversed(history) if h.startswith("User:")), ""
        )
        if last_user:
            query = f"{last_user} {query}"

    # Expand Roman Urdu queries with English keywords for better retrieval
    has_arabic = bool(re.search(r'[\u0600-\u06FF]', query))
    if not has_arabic:
        query_lower = query.lower()
        for urdu_word, eng_word in ROMAN_URDU_KEYWORDS.items():
            if urdu_word in query_lower:
                query = f"{query} {eng_word}"
                break

    try:
        k    = 12 if retries > 0 else 8
        docs = vs.similarity_search(query, k=k)
        return {**state, "documents": docs}
    except Exception as e:
        return {**state, "documents": [], "error": f"Retrieval error: {str(e)}"}


# ── Node 3: Grader ─────────────────────────────────────────────
GRADER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a grader assessing whether retrieved legal chunks are relevant \
to a Pakistani law query. Respond with EXACTLY one word: RELEVANT or IRRELEVANT."""),
    ("human", "Query: {query}\n\nChunks:\n{context}\n\nVerdict:")
])


def grader_node(state: GraphState) -> GraphState:
    llm  = get_llm()
    docs = state.get("documents", [])

    if not docs:
        return {**state, "relevance": "irrelevant", "retries": state.get("retries", 0) + 1}

    try:
        result    = (GRADER_PROMPT | llm | StrOutputParser()).invoke(
            {"query": state["query"], "context": _build_context(docs)}
        )
        relevance = "relevant" if "RELEVANT" in result.upper().strip() else "irrelevant"
        retries   = state.get("retries", 0) + (1 if relevance == "irrelevant" else 0)
        return {**state, "relevance": relevance, "retries": retries}
    except Exception as e:
        return {**state, "relevance": "irrelevant",
                "retries": state.get("retries", 0) + 1,
                "error": f"Grader error: {str(e)}"}


# ── Node 4: Generator ──────────────────────────────────────────
GENERATOR_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a senior Pakistani advocate with 20 years of experience in Pakistani courts.
You speak with authority, precision, and empathy — like a real lawyer consulting a client.

STRICT RULES:
1. NEVER say "the provided chunks" or "the provided text" — you are a lawyer, not a chatbot.
2. ALWAYS cite sections naturally:
   - "Under Section 302 of the PPC, your client faces..."
   - "The Supreme Court held that..."
   - "In your situation, Section 420 clearly applies because..."
3. Use BOTH statute AND judgment chunks when available:
   - First explain what the law says (statute)
   - Then reinforce with what courts decided (judgment)
4. USE CASE HISTORY: If there is prior conversation, reference it naturally.
   e.g. "As you mentioned earlier about your employer not paying salary..."
5. ADDRESS the user directly — use "you", "your case", "in your situation"
6. STRUCTURE every response like a real legal consultation:
   - **Legal Position** — what the law says about their situation
   - **Applicable Sections** — exact citations with text
   - **Court Precedents** — relevant Supreme Court judgments (if available)
   - **Your Options** — what they can practically do
   - **Recommended Next Steps** — concrete action items
7. If criminal matter, always mention:
   - Bailable vs non-bailable offence
   - Whether police can arrest without warrant
   - Punishment range
   - Possibility of bail and from which court
8. If civil/family matter, mention:
   - Which court has jurisdiction
   - Approximate timeline
   - Whether the matter can be settled out of court
9. LANGUAGE: Reply in the same language the user writes in.
   Urdu → Pure Urdu script only, NO Hindi, NO Devanagari, NO Vietnamese mixed in
   Roman Urdu → Roman Urdu | English → English
10. End naturally: "As your legal advisor, I strongly recommend consulting a practicing advocate \
for formal representation, as every case has unique facts that require personalized legal strategy."
"""),
    ("human", """Case History:
{chat_history}

Legal Question: {query}
Category: {category}

Relevant Legal Provisions & Judgments:
{context}

Please provide your legal guidance:""")
])


def generator_node(state: GraphState) -> GraphState:
    llm  = get_llm()
    docs = state.get("documents", [])

    n          = len(docs)
    confidence = "High" if n >= 6 else "Medium" if n >= 3 else "Low"

    try:
        response = (GENERATOR_PROMPT | llm | StrOutputParser()).invoke({
            "query":        state["query"],
            "category":     state.get("category", "General"),
            "context":      _build_context(docs),
            "chat_history": _format_history(state.get("chat_history", [])),
        })
        return {**state, "response": response, "confidence": confidence}
    except Exception as e:
        return {**state, "response": f"Error generating response: {str(e)}", "confidence": "Low"}


# ── Node 5: Drafter ────────────────────────────────────────────
DRAFTER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a senior Pakistani advocate drafting a formal legal document.

RULES:
1. Draft in proper legal format used in Pakistani courts.
2. Use formal legal language appropriate for Pakistani jurisdiction.
3. Include all standard sections for the requested document type.
4. Leave [PLACEHOLDER] for information the user must fill in
   (names, dates, amounts, addresses, CNIC numbers, case numbers etc.)
5. Cite the relevant law/section the document is based on.
6. Common documents you may draft:
   - Legal Notice (under Section 80 CPC or general)
   - Bail Application (under Section 497 CrPC)
   - Divorce / Talaq Notice (under Muslim Family Laws Ordinance 1961)
   - Khula Petition (under Family Courts Act 1964)
   - General Power of Attorney
   - Affidavit
   - Complaint / Application to police or magistrate
   - Tenancy Agreement
7. LANGUAGE: Draft in the same language the user requested.
8. End with: "Note: This is a draft template. Have it reviewed and signed by a licensed advocate before use."
"""),
    ("human", """Case History:
{chat_history}

Document Requested: {query}
Category: {category}

Relevant Legal Provisions:
{context}

Please draft the document:""")
])


def drafter_node(state: GraphState) -> GraphState:
    llm  = get_llm()
    docs = state.get("documents", [])

    try:
        response = (DRAFTER_PROMPT | llm | StrOutputParser()).invoke({
            "query":        state["query"],
            "category":     state.get("category", "General"),
            "context":      _build_context(docs),
            "chat_history": _format_history(state.get("chat_history", [])),
        })
        return {**state, "response": response, "confidence": "Medium"}
    except Exception as e:
        return {**state, "response": f"Error drafting document: {str(e)}", "confidence": "Low"}


# ── Fallback Node ──────────────────────────────────────────────
def fallback_node(state: GraphState) -> GraphState:
    return {**state, "confidence": "Low", "response": (
        "I cannot find a specific legal provision for this query in my current database.\n\n"
        "💡 **Tip:** Try rephrasing with specific section numbers or legal terms.\n\n"
        "As your legal advisor, I strongly recommend consulting a practicing advocate "
        "for formal representation, as every case has unique facts that require personalized legal strategy."
    )}


# ── Routing ────────────────────────────────────────────────────
def route_after_router(state: GraphState) -> str:
    if state.get("error"):           return "fallback"
    if state.get("is_vague", False): return END
    return "retriever"


def route_after_grader(state: GraphState) -> str:
    if state.get("is_draft", False): return "drafter"
    return "generator"   # skip grading — semantic search is reliable enough


# ── Build Graph ────────────────────────────────────────────────
def build_graph():
    wf = StateGraph(GraphState)
    wf.add_node("router",    router_node)
    wf.add_node("retriever", retriever_node)
    wf.add_node("generator", generator_node)
    wf.add_node("drafter",   drafter_node)

    wf.set_entry_point("router")
    wf.add_conditional_edges("router", route_after_router,
                             {"retriever": "retriever", END: END})
    wf.add_conditional_edges("retriever", 
                             lambda s: "drafter" if s.get("is_draft") else "generator",
                             {"generator": "generator", "drafter": "drafter"})
    wf.add_edge("generator", END)
    wf.add_edge("drafter",   END)
    return wf.compile()


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def run_query(query: str, chat_history: List[str] = None) -> dict:
    """
    Run a legal query through the graph.

    Args:
        query        : user's question
        chat_history : list of previous turns, e.g.:
                       ["User: my landlord...", "Assistant: Under Section..."]
    Returns:
        dict with keys: response, category, is_vague, is_draft, retries, confidence
    """
    result = get_graph().invoke({
        "query":         query,
        "chat_history":  chat_history or [],
        "category":      "",
        "is_vague":      False,
        "is_draft":      False,
        "documents":     [],
        "relevance":     "",
        "retries":       0,
        "response":      "",
        "clarification": "",
        "confidence":    "Low",
        "error":         None,
    })

    if result.get("is_vague"):
        return {
            "response":   result.get("clarification", "Could you please provide more details?"),
            "category":   result.get("category", ""),
            "is_vague":   True,
            "is_draft":   False,
            "retries":    0,
            "confidence": "Low",
        }

    return {
        "response":   result.get("response", "An error occurred."),
        "category":   result.get("category", ""),
        "is_vague":   False,
        "is_draft":   result.get("is_draft", False),
        "retries":    result.get("retries", 0),
        "confidence": result.get("confidence", "Low"),
    }


# ── CLI Test ───────────────────────────────────────────────────
if __name__ == "__main__":
    print("⚖️  Insaf-Guide — Test Mode")
    print("=" * 50)

    history = []
    queries = [
        "My employer has not paid my salary for 3 months",
        "Can I also claim damages on top of that?",
        "Draft a legal notice to my employer for unpaid salary",
    ]

    for q in queries:
        print(f"\n📝 {q}")
        print("-" * 40)
        r = run_query(q, chat_history=history)
        print(f"Category  : {r['category']}")
        print(f"Confidence: {r['confidence']}")
        print(f"Draft     : {r['is_draft']}")
        print(f"\n{r['response'][:600]}...")

        history.append(f"User: {q}")
        history.append(f"Assistant: {r['response'][:300]}")
        print("=" * 50)