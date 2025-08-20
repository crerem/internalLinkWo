import pandas as pd
import math
import re
from openai import OpenAI
from pinecone import Pinecone
from IPython.display import clear_output

# Setup your OpenAI and Pinecone API keys

openai_client = OpenAI(api_key='add your key')  # Instantiate OpenAI client
pinecone = Pinecone(api_key='add your key')


# Connect to an existing Pinecone index
index_name = "seopine"
index = pinecone.Index(index_name)

def clean_meta(row, chunk_info=None):
    raw = {
        "title":            row["Title"],
        "category":         row["Categories"],
        "type":             row["Post Type"],
        "publish_date":     row["Date"],
        "meta_description": row["Meta Description"],
        "seo_title":        row["SEO Title"],
    }
    
    # Add chunk information if provided
    if chunk_info:
        raw["chunk_heading"] = chunk_info["heading"]
        raw["chunk_index"] = chunk_info["index"]
    
    return {k: str(v)
            for k, v in raw.items()
            if v is not None
               and not (isinstance(v, float) and math.isnan(v))
               and v != ""}

def chunk_by_headings(content, title):
    """Split content into chunks based on H1 and H2 headings only, minimum 200 words"""
    if not content or not isinstance(content, str):
        return []
    
    # Pattern to match only H1 and H2 headings
    heading_pattern = r'<h([12])[^>]*>(.*?)</h\1>'
    
    chunks = []
    
    # Find all H1 and H2 headings
    headings = list(re.finditer(heading_pattern, content, re.IGNORECASE | re.DOTALL))
    
    # If no headings found, treat entire content as one chunk
    if not headings:
        word_count = len(content.split())
        if word_count >= 200:
            chunks.append({
                'heading': title,
                'content': content
            })
        return chunks
    
    # Process each heading section
    for i, heading_match in enumerate(headings):
        heading_end = heading_match.end()
        
        # Extract heading text (remove HTML tags)
        heading_text = re.sub(r'<[^>]+>', '', heading_match.group(2)).strip()
        
        # Find content between this heading and the next
        if i + 1 < len(headings):
            next_heading_start = headings[i + 1].start()
            section_content = content[heading_end:next_heading_start]
        else:
            section_content = content[heading_end:]
        
        # Clean up the section content
        section_content = section_content.strip()
        
        # Check word count - only add if 200+ words
        word_count = len(section_content.split())
        if section_content and word_count >= 200:
            chunks.append({
                'heading': heading_text,
                'content': section_content
            })
    
    return chunks

def generate_embeddings(text):
    """
    Generates an embedding for the given text using OpenAI's API.
    Returns None if text is invalid or an error occurs.
    """
    try:
        if not text or not isinstance(text, str):
            raise ValueError("Input text must be a non-empty string.")

        result = openai_client.embeddings.create(
            input=text,
            model="text-embedding-3-large",
            dimensions=768          # <-- stay compatible with the index     
        )

        clear_output(wait=True)  # Clear output for a fresh display

        if hasattr(result, 'data') and len(result.data) > 0:
            print("API Response:", result)
            return result.data[0].embedding
        else:
            raise ValueError("Invalid response from the OpenAI API. No data returned.")

    except ValueError as ve:
        print(f"ValueError: {ve}")
        return None
    except Exception as e:
        print(f"An error occurred while generating embeddings: {e}")
        return None

# Clear the existing index
print("Clearing existing index...")
index.delete(delete_all=True)
print("Index cleared successfully.")

# Load your articles from a CSV
df = pd.read_csv('sample.csv')

# Process each article
for idx, row in df.iterrows():
    try:
        clear_output(wait=True)
        content = row["Content"]
        title = row["Title"]
        
        # Get chunks based on headings
        chunks = chunk_by_headings(content, title)
        
        # Process each chunk
        for i, chunk in enumerate(chunks):
            # Create chunk text (heading + content)
            chunk_text = f"{chunk['heading']}\n\n{chunk['content']}"
            
            vector = generate_embeddings(chunk_text)

            if vector is None:
                print(f"Skipping chunk {i} of article ID {row['Permalink']} due to empty or invalid embedding.")
                continue
            
            # Create chunk metadata
            chunk_info = {
                "heading": chunk['heading'],
                "index": i
            }
            
            meta = clean_meta(row, chunk_info)
            
            # Create unique ID for this chunk
            chunk_id = f"{row['Permalink']}_chunk_{i}"
            
            index.upsert([(chunk_id, vector, meta)])
    
    except Exception as e:
        clear_output(wait=True)
        print(f"Error processing article ID {row['Permalink']}: {str(e)}")

print("Embeddings are successfully stored in the vector database.")