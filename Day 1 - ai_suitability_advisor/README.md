# Use case

A delivery manager gets many requests that say 'use AI'. Build a small Python decision helper that judges whether each business requirement really needs AI, and which kind. Use at least these 8 requirements in your code, plus 2 of your own: 
(1) validate PAN number format; 
(2) predict which customers will cancel next month; 
(3) summarise long support emails; 
(4) detect defects in product photos; (5) calculate GST on an invoice; 
(6) forecast weekly product demand; 
(7) answer employee questions from the HR policy PDF; 
(8) sort invoices by amount.

# Your solution must have

A list of requirements (at least 10) stored as data, each with a few yes/no attributes you define (for example: fixed rules possible, needs learning from data, unstructured input such as text or images, needs generated content, data available).

A decision function that classifies each requirement into one of: No AI (rules/code), Analytics/BI, Classical ML, Deep Learning, or Generative AI, and returns the reasons for its choice.

A short explanation (in markdown or comments) of AI vs ML vs Deep Learning vs Generative AI that your categories are based on.

A lifecycle map: for each AI-suitable requirement, list the 5 project stages (problem framing, data, model, deployment, monitoring) with one concrete task each and the role responsible (for example data engineer, data scientist, ML engineer, product owner).

A report written to a CSV or markdown file with one row per requirement: decision, reasons, risks and first next step.

A few assert-based tests showing that obvious cases (GST calculation, PAN validation) are classified as No AI and that photo defects go to Deep Learning.

A README with how to run and a sample output.

# AI Suitability Advisor for Business Requirements

## Overview
A small Python decision helper that recommends the practical technology category for business requirements. It deliberately does not recommend AI when fixed rules, sorting, or formulas are enough.

Categories:
- **No AI (Rules/Code):** deterministic rules, validation and calculations.
- **Analytics/BI:** reporting, aggregation and descriptive trends.
- **Classical ML:** predictive or classification patterns from structured data.
- **Deep Learning:** complex unstructured inputs, especially images.
- **Generative AI:** summaries and grounded natural-language answers/content.

These categories overlap in real systems; this tool chooses a pragmatic implementation recommendation using transparent attributes and rules. It is an advisory prototype, not an automated architecture decision.

## Requirements covered
1. PAN format validation
2. Customer churn prediction
3. Support email summarization
4. Product photo defect detection
5. GST calculation
6. Weekly product demand forecasting
7. HR policy PDF question answering
8. Sorting invoices by amount
9. Monthly sales KPI dashboard (extension)
10. Routing incoming support tickets (extension)

## How to run
Python 3.8+ is recommended. No external packages are required.

```bash
python ai_suitability_advisor.py
```

The program prints each requirement's recommendation, reasons, risk and next step, prints a lifecycle map for requirements that are not classified as No AI, and writes `report.csv` in the current directory.

Run the tests:

```bash
python test_decisions.py
```

## Sample output (abridged)

```text
AI SUITABILITY ADVISOR
======================================================================
1. Validate PAN number format -> No AI (Rules/Code)
   Reasons: A deterministic rule, formula or sorting algorithm can solve it. | No learned model is required for the described task.
   Risk: Incorrect rules, edge cases or input validation may cause errors.
   Next step: Write the rule, validate edge cases and add unit tests.
2. Predict customer churn -> Classical ML
   Reasons: The task predicts an outcome or learns patterns from examples. | Historical labelled or target data can support model training and evaluation. | Data is available to begin assessing model feasibility.
...
CSV report written to report.csv

LIFECYCLE MAP (for non-rule recommendations)
- Predict customer churn [Classical ML]
  Problem framing: Define target, prediction horizon and success metric. (Role: Product Owner / Data Scientist)
...
```

## Lifecycle stages
Each non-rule category has five stages in the output:
1. Problem framing
2. Data
3. Model / analysis
4. Deployment
5. Monitoring

Each stage includes a concrete task and a suggested responsible role.

## Report
The CSV has one row per requirement and the columns: ID, requirement, decision, reasons, risks, and first next step.

## Tests
Assert-based tests check the expected classifications for PAN validation, GST, invoice sorting, defect photos, churn, email summaries, HR-policy Q&A, and the KPI dashboard.
