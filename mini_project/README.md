# AI-55: App Review Feature-Request Miner

## Overview
An AI-powered application that analyzes app reviews, identifies bugs and feature requests, and creates a prioritized product backlog.

## Technologies
- Python
- Streamlit
- Pandas
- Groq AI

## Dataset
`data/app_reviews.csv` — synthetic app review dataset.

## Features
- CSV upload and validation
- Review preview
- Average rating by app version
- AI review classification
- Similar request clustering
- Prioritized product backlog
- User stories for top requests
- Device and version breakdown
- CSV backlog download

## AI Model
openai/gpt-oss-20b

## Installation
```bash
pip install -r requirements.txt
```

## Run
```bash
streamlit run app.py
```

## API Configuration
Configure GROQ_API_KEY in `.streamlit/secrets.toml`. Never upload API keys to GitHub.

## Testing
See `test-log.md`.

## Responsible AI
- Synthetic data used.
- AI classifications require human review.
- Numerical counts are calculated using Pandas.
