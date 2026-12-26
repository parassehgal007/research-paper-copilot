import re
from typing import Any

from langchain_ollama import ChatOllama

CITATION_PATTERN = re.compile(r"\[([^\[\]]+?,\s*p\.\s*[^\]]+)\]")


def _normalize_source_page(source: Any, page: Any) -> str:
    src = str(source).strip() if source else "unknown"
    if page is None or str(page).strip() == "":
        pg = "?"
    else:
        pg = str(page).strip()
        if pg.endswith(".0") and pg[:-2].isdigit():
            pg = pg[:-2]
    return f"{src}, p. {pg}"


def generate_grounded_response(
    hits: list[dict] | None,
    query: str,
    model: str = "llama3.2",
) -> dict[str, Any]:
    if not hits:
        return {
            "answer": "I don't know the answer based on the provided papers",
            "citations": [],
            "unverified_citations": [],
        }

    allowed_citations = {
        _normalize_source_page(h.get("source"), h.get("page")) for h in hits
    }

    context_blocks = []
    for i, h in enumerate(hits, start=1):
        label = _normalize_source_page(h.get("source"), h.get("page"))
        context_blocks.append(
            f"Source {i} ({label}):\n{h.get('text', '')}"
        )
    context = "\n\n".join(context_blocks)

    prompt = f"""Answer the question using ONLY the context given below.
Rules:
- Every factual sentence MUST end with at least one citation in the exact format [source, p. X] using ONLY the Allowed sources below.
- Example: Luciferin is the light-emitting substrate in bioluminescence [Deep-Sea Bioluminescence.pdf, p. 1].
- Do not invent page numbers, filenames, or outside facts.
- If the answer is not available in the context, reply exactly: "I don't know the answer based on the provided papers"

Allowed sources:
{chr(10).join(f"- {c}" for c in sorted(allowed_citations))}

Question: {query}

Context:
{context}
"""

    llm = ChatOllama(model=model, temperature=0)
    response = llm.invoke(prompt)
    raw_answer = (response.content or "").strip()

    found_citations = [
        re.sub(r"\s+", " ", match.strip())
        for match in CITATION_PATTERN.findall(raw_answer)
    ]
    verified = [c for c in found_citations if c in allowed_citations]
    unverified = [c for c in found_citations if c not in allowed_citations]

    final_answer = raw_answer
    if unverified:
        # Keep the prose intact for CLI debugging while surfacing fabricated/mismatched tags.
        final_answer += f"\n\n[Grounding warning: unverified citations {unverified}]"

    return {
        "answer": final_answer,
        "citations": sorted(set(verified)),
        "unverified_citations": sorted(set(unverified)),
    }


def generate_response(
    hits: list[dict] | None,
    query: str,
    model: str = "llama3.2",
) -> str:
    return generate_grounded_response(hits=hits, query=query, model=model)["answer"]