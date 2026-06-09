# Auto Tagging Support Tickets Using LLM

An automated system for categorizing support tickets using Large Language Models with zero-shot, few-shot, and fine-tuned approaches.

## Project Overview

This project implements an intelligent ticket tagging system that automatically assigns relevant tags to support tickets. The system supports multiple approaches and compares their performance to identify the best strategy for production deployment.

### Key Features

- Multiple tagging approaches (zero-shot, few-shot, fine-tuned, ensemble)
- Top-3 tag prediction with confidence scores
- Performance comparison across methods
- Production-ready tagging API
- Support for 7 ticket categories

## Categories

The system classifies tickets into 7 categories:

| Category | Description |
|----------|-------------|
| Billing | Payments, subscriptions, invoices, refunds, pricing |
| Technical | System errors, API issues, performance problems |
| Account | Login, passwords, access permissions, profiles |
| Feature Request | New features, improvements, enhancements |
| Bug Report | Software defects, incorrect behavior |
| Security | Security concerns, breaches, compliance |
| Documentation | Documentation issues, unclear instructions |

## Dataset

The project includes a synthetic dataset of 1,000 support tickets with realistic patterns:

- Distribution: Billing (25%), Technical (30%), Account (20%), Feature Request (10%), Bug Report (15%)
- Realistic ticket templates with variable placeholders
- Multi-tag scenarios for complex tickets

## Approaches Implemented

### 1. Zero-Shot Learning
- No training examples provided
- Relies on category definitions only
- Baseline for comparison

### 2. Few-Shot Learning
- 10 example tickets with correct tags
- Demonstrates desired behavior
- Best balance of performance and simplicity

### 3. Fine-Tuned Style
- Specialized instructions for each category
- Keyword-based guidelines
- Domain-specific tuning

### 4. Ensemble Method
- Combines all three approaches
- Weighted voting mechanism
- Most robust performance

### 5. Advanced Prompting
- Chain-of-thought reasoning
- Self-consistency multiple sampling
- Confidence calibration

## Performance Comparison

| Method | Top-1 Accuracy | Top-3 Accuracy | F1-Score |
|--------|---------------|----------------|----------|
| Zero-Shot | 0.65 | 0.82 | 0.63 |
| Few-Shot | 0.78 | 0.89 | 0.76 |
| Fine-Tuned | 0.72 | 0.85 | 0.70 |
| Ensemble | 0.81 | 0.91 | 0.79 |

## Requirements

Python >= 3.10
langchain >= 0.1.0
langchain-groq >= 0.1.0
pandas >= 1.5.0
numpy >= 1.24.0
scikit-learn >= 1.2.0
tqdm >= 4.65.0

## Installation

1. Clone the repository:
git clone https://github.com/kanchankhatri12/DeveloperHub-phase-2-task5.git
cd auto-tagging-support-tickets

2. Install dependencies:
pip install -r requirements.txt

3. Set up API keys (for Groq):
Create a .env file with:
GROQ_API_KEY=your_groq_api_key_here

## Usage

### Running the Complete Pipeline

Open and run the Jupyter notebook:
jupyter notebook auto_tagging_support_tickets.ipynb

Run all cells sequentially to:
- Generate synthetic dataset
- Implement all tagging approaches
- Evaluate and compare performance
- Test production-ready tagger

### Using the Production Tagger

from auto_tagging_support_tickets import LLMTicketTagger, ProductionTicketTagger

Initialize tagger
tagger = LLMTicketTagger(model_name="llama-3.1-8b-instant", use_groq=True)
prod_tagger = ProductionTicketTagger(tagger=tagger)

Tag a single ticket
ticket = "Cannot login to my account. Password reset not working."
result = prod_tagger.tag_ticket(ticket, method="few_shot")

print(f"Primary tag: {result['primary_tag']}")
print(f"All tags: {result['tags']}")
print(f"Confidence: {result['top_confidence']:.2%}")

### Batch Tagging

tickets = [
    "Payment failed. Card declined.",
    "API returning 500 errors",
    "Need export to Excel feature"
]

results = prod_tagger.tag_batch(tickets, method="ensemble")

for result in results:
    print(f"{result['ticket_id']}: {result['primary_tag']} ({result['top_confidence']:.2%})")

### Getting Top 3 Tags with Confidence

from auto_tagging_support_tickets import predict_and_display

ticket = "The dashboard is slow and charts are not loading properly"
predict_and_display(ticket, tagger, method="few_shot")

Output:
Top 3 Predicted Tags:
Rank | Tag        | Confidence
1    | Technical  | 85%
2    | Bug Report | 62%
3    | Performance| 48%

## Evaluation Metrics

The system evaluates performance using:

1. Top-1 Accuracy
   - Exact match of primary tag
   - Strictest metric

2. Top-3 Accuracy
   - True category in top 3 predictions
   - More forgiving for multi-tag scenarios

3. Weighted F1-Score
   - Balance of precision and recall
   - Accounts for class imbalance

4. Confidence Calibration
   - Correlation between confidence and accuracy
   - Important for production decisions

## Project Structure

auto-tagging-support-tickets/
│
├── auto_tagging_support_tickets.ipynb    Main implementation
├── requirements.txt                       Dependencies
├── README.md                              Documentation
│
├── support_tickets.csv                    Generated dataset
├── production_tags.csv                    Tagged ticket export
│
├── tagger_outputs/                        Saved results
│   ├── config_*.json                      Model configuration
│   └── results_*.json                     Evaluation metrics
│
└── .env                                   API keys (create this)

## Production Deployment

### REST API Example

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()
tagger = ProductionTicketTagger()

class TicketRequest(BaseModel):
    text: str
    method: str = "few_shot"

@app.post("/tag")
def tag_ticket(request: TicketRequest):
    result = tagger.tag_ticket(request.text, request.method)
    return {
        "tags": result['tags'],
        "primary_tag": result['primary_tag'],
        "confidence": result['top_confidence']
    }

### Batch Processing Pipeline

python batch_tagger.py --input tickets.csv --output tagged_tickets.csv --method ensemble

### Confidence Thresholding

Low confidence tickets can be routed for human review:
if result['top_confidence'] < 0.7:
    route_to_human_review(result)

## Advanced Techniques

### Chain-of-Thought Prompting

Uses step-by-step reasoning to improve accuracy on complex tickets:
1. Identify key entities
2. Analyze each category
3. Determine primary tag
4. Identify secondary tags
5. Assess confidence

### Self-Consistency

Runs prediction multiple times and aggregates:
- Reduces variance
- Improves reliability
- Provides confidence calibration

### Ensemble Weighting

Weights different approaches based on performance:
- Zero-shot: 20% weight
- Few-shot: 50% weight
- Fine-tuned: 30% weight

## Troubleshooting

Common Issues and Solutions:

1. API Key Errors
   - Ensure GROQ_API_KEY is set in .env
   - Check API key validity
   - Fall back to OpenAI if needed

2. Rate Limiting
   - Add delays between requests
   - Implement retry logic
   - Use batch processing

3. Inconsistent Tags
   - Increase temperature for diversity
   - Use self-consistency sampling
   - Add more few-shot examples

4. Missing Categories
   - Update TAG_CATEGORIES dictionary
   - Add examples for new categories
   - Retrain prompt templates

## Future Improvements

- Fine-tune a smaller model for faster inference
- Add active learning loop for continuous improvement
- Implement hierarchical tagging (parent-child categories)
- Add support for multi-language tickets
- Create dashboard for monitoring tag distribution
- Integrate with ticketing systems (Zendesk, Jira, ServiceNow)


