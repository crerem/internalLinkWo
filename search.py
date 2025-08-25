import pandas as pd
import math  # only needed if you keep math.isnan in clean_meta
from openai import OpenAI
from pinecone import Pinecone
from IPython.display import clear_output
from tabulate import tabulate  # nice table formatting for console output


openai_client = OpenAI(api_key='')  # Instantiate OpenAI client
pinecone = Pinecone(api_key='')

# Connect to an existing Pinecone index (768‑dim, cosine)
index = pinecone.Index("seopine")

# -----------------------------------------------------------------------------
# 1. Embedding helper – unchanged except for clearer docstring
# -----------------------------------------------------------------------------

def generate_embeddings(text: str, *, dims: int = 768):
    """Return a `dims`‑dimensional embedding for *text* using text‑embedding‑3‑large."""
    if not text or not isinstance(text, str):
        raise ValueError("Input text must be a non‑empty string.")

    resp = openai_client.embeddings.create(
        input=text,
        model="text-embedding-3-large",
        dimensions=dims,
    )
    return resp.data[0].embedding

# -----------------------------------------------------------------------------
# 2. Keyword → nearest‑article without category filter
# -----------------------------------------------------------------------------

def match_keywords_to_index(keywords: list[str], *, top_k: int = 5):
    """For each keyword, return the *top_k* closest article chunks (no metadata filter)."""
    for kw in keywords:
        try:
            clear_output(wait=True)
            print(f"\n{'='*60}")
            print(f"KEYWORD: {kw}")
            print(f"{'='*60}")

            vec = generate_embeddings(kw)
            if not vec:
                raise RuntimeError("empty embedding returned")

            res = index.query(
                vector=vec,
                top_k=top_k,
                include_metadata=True,
            )

            if res["matches"]:
                for i, match in enumerate(res["matches"][:top_k], 1):
                    print(f"\n{i}. MATCH SCORE: {match['score']:.3f}")
                    print(f"   Title: {match['metadata'].get('title', 'Unknown')}")
                    print(f"   Section: {match['metadata'].get('chunk_heading', 'Main Content')}")
                    print(f"   URL: {match['id']}")
            else:
                print("\n❌ No matches found")

        except Exception as exc:
            clear_output(wait=True)
            print(f"\n❌ Error processing '{kw}': {exc}")
    
    print(f"\n{'='*60}")
    print("SEARCH COMPLETE")
    print(f"{'='*60}")

if __name__ == "__main__":
    sample_keywords = [
        "real estate seo",
    ]

    match_keywords_to_index(sample_keywords)
