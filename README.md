# Semantic SEO Toolkit

AI-powered content analysis and internal linking using OpenAI embeddings and Pinecone vector database.

## Overview

This toolkit transforms SEO content analysis from keyword-based matching to semantic understanding using vector embeddings. It enables automated internal linking suggestions, content gap analysis, and semantic relationship discovery.

## Features

- **Semantic Content Chunking**: Split articles by headings with configurable word limits
- **Vector Embeddings**: Generate 768-dimensional semantic representations using OpenAI
- **Vector Database Storage**: Efficient similarity search with Pinecone
- **Internal Linking Discovery**: Find semantically related content across your site
- **Flexible Search Options**: Full-article vs chunked content approaches

## Prerequisites

- Python 3.8+
- OpenAI API key
- Pinecone API key
- CSV export of your articles

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/semantic-seo-toolkit.git
cd semantic-seo-toolkit
```

2. Install dependencies:
```bash
pip install openai pandas pinecone-client tabulate ipython numpy
```

3. Set up your API keys:
```python
# In your scripts, replace with your actual keys:
openai_client = OpenAI(api_key='your-openai-api-key')
pinecone = Pinecone(api_key='your-pinecone-api-key')
```

## Quick Start

### 1. Prepare Your Data

Export your articles to CSV with these columns:
- `Title`: Article title
- `Content`: Full article content (HTML or plain text)
- `Categories`: Content categories
- `Post Type`: Article type (post, page, etc.)
- `Date`: Publication date
- `Permalink`: Article URL/slug
- `Meta Description`: SEO meta description
- `SEO Title`: SEO title tag

Save as `sample.csv` in the project directory.

### 2. Create Pinecone Index

Create a new index in Pinecone console:
- **Name**: `seopine` (or update in scripts)
- **Dimensions**: 768
- **Metric**: Cosine
- **Cloud**: AWS (recommended)
- **Region**: us-east-1

### 3. Choose Your Approach

**Option A: Chunked Content (Recommended)**
```bash
python pinecode.py
```
Splits articles into semantic sections for precise matching.
