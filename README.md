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
```bashgit clone https://github.com/yourusername/semantic-seo-toolkit.git
cd semantic-seo-toolkit
