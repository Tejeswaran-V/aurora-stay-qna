
import os
import re
from langchain_openai import ChatOpenAI

STOP_WORDS = {
    "a", "an", "and", "are", "at", "can", "do", "for", "how", "i",
    "in", "is", "it", "my", "of", "on", "or", "the", "to", "was", "what", "with", "you"
}

def expand_retrieval_terms(query: str) -> set[str]:
    query_lower = query.lower()
    terms = {
        token for token in re.findall(r"[a-z0-9-]+", query_lower)
        if token not in STOP_WORDS and len(token) > 1
    }

    if terms & {"loud", "noise", "noisy", "disturbance", "midnight"}:
        terms.update({"quiet", "hours", "complaint", "disturbances"})

    return terms

def expand_semantic_query(query: str) -> str:
    query_terms = set(re.findall(r"[a-z0-9-]+", query.lower()))
    noise_terms = {"loud", "noise", "noisy", "disturbance", "midnight"}

    if query_terms & noise_terms:
        return f"{query} quiet hours complaint disturbance"

    return query

def retrieve(query: str, k: int = 5, vectorstore=None, lc_docs=None) -> list[str]:
    candidate_k = min(len(lc_docs), max(k * 4, 20))
    expanded_query = expand_semantic_query(query)
    semantic_docs = vectorstore.similarity_search(expanded_query, k=candidate_k)
    semantic_rank = {
        (document.page_content, tuple(sorted(document.metadata.items()))): rank
        for rank, document in enumerate(semantic_docs)
    }

    query_terms = expand_retrieval_terms(query)
    property_ids = set(re.findall(r"ash-[a-z]{3}", query.lower()))
    noise_terms = {"loud", "noise", "noisy", "disturbance", "midnight"}
    noise_intent = bool(set(re.findall(r"[a-z0-9-]+", query.lower())) & noise_terms)
    operational_terms = {"quiet", "hours", "complaint", "disturbances"}
    ranked_chunks = []

    for document in lc_docs:
        document_key = (document.page_content, tuple(sorted(document.metadata.items())))
        content_lower = document.page_content.lower()
        content_terms = set(re.findall(r"[a-z0-9-]+", content_lower))

        semantic_score = 0.0
        if document_key in semantic_rank:
            semantic_score = 1 - (semantic_rank[document_key] / candidate_k)

        lexical_score = len(query_terms & content_terms) / max(len(query_terms), 1)
        property_score = 2.0 if property_ids and property_ids <= content_terms else 0.0
        operational_score = 0.0
        if noise_intent:
            operational_score = 1.5 * (len(operational_terms & content_terms) / len(operational_terms))

        hybrid_score = (
            0.45 * semantic_score
            + 0.30 * lexical_score
            + property_score
            + operational_score
        )

        if semantic_score > 0 or lexical_score > 0 or property_score > 0:
            ranked_chunks.append((hybrid_score, document))

    ranked_chunks.sort(key=lambda item: item[0], reverse=True)

    unique_chunks = []
    seen_content = set()
    for _, document in ranked_chunks:
        if document.page_content not in seen_content:
            unique_chunks.append(document)
            seen_content.add(document.page_content)
        if len(unique_chunks) == k:
            break

    return [
        f"Content:\n{document.page_content}\n\nMetadata:\n{document.metadata}"
        for document in unique_chunks
    ]

# Define the generation function that prompts the LLM with the retrieved context
def generate(query, retrieved_chunks, model) -> str:

    rules = """
    1. Answer using only facts explicitly supported by the retrieved policy information.
    2. Answer the user's specific question directly and keep the response concise.
    3. Preserve relevant conditions, limits, exceptions, and property-specific details.
    4. Do not guess, use outside knowledge, or treat a group-wide baseline as a property-specific rule.
    5. Cite the supporting source document names shown in the retrieved metadata. Do not invent citations.
    6. If the retrieved information is insufficient, say: "The retrieved policy information does not provide enough detail to answer this question; please verify with the property team."
    7. If retrieved sources conflict, identify the conflict and recommend verification rather than choosing a rule without evidence.
    """

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    {rules}

    Answer:
    """

    return model.invoke(prompt)

def rag(query: str, k: int = 5, model_name: str = "gpt-4o-mini", temperature: float = 0.1, top_p: float = 1.0, max_tokens: int = 512, vectorstore=None, lc_docs=None):
    model = ChatOpenAI(model=model_name, temperature=temperature, top_p=top_p, max_tokens=max_tokens, openai_api_key=os.getenv("OPENAI_API_KEY"), openai_api_base=os.getenv("OPENAI_API_BASE"))
    retrieved_chunks = retrieve(query=query, k=k, vectorstore=vectorstore, lc_docs=lc_docs)
    answer = generate(query, retrieved_chunks, model)
    return answer.content, retrieved_chunks
