"""
AI Suitability Advisor for Business Requirements
A rule-based decision helper: it recommends a technology category, not a trained model.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import csv


@dataclass
class Requirement:
    id: int
    name: str
    description: str
    fixed_rules_possible: bool
    needs_learning_from_data: bool
    unstructured_input: bool
    needs_generated_content: bool
    data_available: bool
    historical_data: bool
    predictive_or_pattern_task: bool


REQUIREMENTS: List[Requirement] = [
    Requirement(1, "Validate PAN number format", "Check whether a PAN string matches the expected format.",
               True, False, False, False, True, False, False),
    Requirement(2, "Predict customer churn", "Predict customers likely to cancel next month.",
               False, True, False, False, True, True, True),
    Requirement(3, "Summarise support emails", "Produce concise summaries of long customer support emails.",
               False, True, True, True, True, False, False),
    Requirement(4, "Detect defects in product photos", "Identify visible defects from product images.",
               False, True, True, False, True, True, True),
    Requirement(5, "Calculate GST on invoice", "Calculate GST using configured tax rates and invoice amounts.",
               True, False, False, False, True, False, False),
    Requirement(6, "Forecast weekly product demand", "Estimate future demand from historical sales and related signals.",
               False, True, False, False, True, True, True),
    Requirement(7, "Answer questions from HR policy PDF", "Answer employee questions using policy document content.",
               False, True, True, True, True, False, False),
    Requirement(8, "Sort invoices by amount", "Sort invoices by their numeric total, from lowest to highest.",
               True, False, False, False, True, False, False),
    Requirement(9, "Create monthly sales KPI dashboard", "Aggregate sales and show trends, KPIs and comparisons.",
               True, False, False, False, True, True, False),
    Requirement(10, "Route incoming support tickets", "Assign support tickets to teams based on message content.",
               False, True, True, False, True, True, True),
]


# AI vs ML vs Deep Learning vs Generative AI:
# - AI is the broad field of making systems perform tasks that seem intelligent.
# - ML is a subset of AI that learns patterns from examples/data rather than relying
#   only on manually written rules.
# - Deep Learning is a subset of ML that uses multi-layer neural networks and is
#   especially useful for complex inputs such as images, audio and language.
# - Generative AI produces new content (e.g., text summaries or answers). It often
#   uses deep-learning foundation models. These categories overlap in real systems.
# The advisor below chooses a practical implementation category for each task.


def classify(req: Requirement) -> Tuple[str, List[str]]:
    """Return (category, reasons) based on the requirement's attributes."""
    reasons: List[str] = []

    # Reporting and trend analysis are generally descriptive analytics, not ML.
    if req.historical_data and not req.needs_learning_from_data and not req.predictive_or_pattern_task:
        reasons.append("The requirement describes aggregation, reporting or trend analysis.")
        reasons.append("SQL, spreadsheets or BI tools can provide the insight without a predictive model.")
        return "Analytics/BI", reasons

    # Explicit deterministic tasks should not be needlessly turned into AI problems.
    if req.fixed_rules_possible and not req.needs_learning_from_data:
        reasons.append("A deterministic rule, formula or sorting algorithm can solve it.")
        reasons.append("No learned model is required for the described task.")
        return "No AI (Rules/Code)", reasons

    # Content creation, summaries and document-grounded Q&A are generative tasks.
    if req.needs_generated_content:
        reasons.append("The task requires generated natural-language content.")
        if req.unstructured_input:
            reasons.append("The input is unstructured text or document content.")
        if req.data_available:
            reasons.append("Relevant source content/data is available to ground the output.")
        else:
            reasons.append("Relevant source data is not yet available; collect it before implementation.")
        return "Generative AI", reasons

    # Image-based perception generally benefits from neural networks.
    if req.unstructured_input and req.needs_learning_from_data and req.predictive_or_pattern_task:
        reasons.append("The task learns patterns from unstructured inputs.")
        reasons.append("Deep neural networks are suitable for complex image/audio/text patterns.")
        reasons.append("Training or evaluation examples are needed to validate performance.")
        return "Deep Learning", reasons

    # Prediction/classification from structured, historical data.
    if req.needs_learning_from_data and req.predictive_or_pattern_task:
        reasons.append("The task predicts an outcome or learns patterns from examples.")
        reasons.append("Historical labelled or target data can support model training and evaluation.")
        if req.data_available:
            reasons.append("Data is available to begin assessing model feasibility.")
        else:
            reasons.append("Data availability is a blocker; identify and collect suitable data.")
        return "Classical ML", reasons

    reasons.append("The attributes do not establish a strong need for a learned or generative model.")
    reasons.append("Clarify the workflow and compare a deterministic baseline first.")
    return "No AI (Rules/Code)", reasons


LIFECYCLE: Dict[str, List[Dict[str, str]]] = {
    "Analytics/BI": [
        {"stage": "Problem framing", "task": "Agree KPI definitions, filters and dashboard users.", "role": "Business Analyst / Product Owner"},
        {"stage": "Data", "task": "Validate sales records and create a clean reporting dataset.", "role": "Data Analyst / Data Engineer"},
        {"stage": "Model", "task": "Build KPI measures, aggregations and trend calculations.", "role": "Data Analyst"},
        {"stage": "Deployment", "task": "Publish dashboard and configure refresh schedule.", "role": "BI Developer"},
        {"stage": "Monitoring", "task": "Check refresh failures, KPI consistency and dashboard usage.", "role": "BI Developer / Business Owner"},
    ],
    "Classical ML": [
        {"stage": "Problem framing", "task": "Define target, prediction horizon and success metric.", "role": "Product Owner / Data Scientist"},
        {"stage": "Data", "task": "Collect historical features and target labels; check leakage and missing values.", "role": "Data Engineer / Data Scientist"},
        {"stage": "Model", "task": "Train, compare and validate baseline and candidate models.", "role": "Data Scientist"},
        {"stage": "Deployment", "task": "Expose model predictions through a batch job or API.", "role": "ML Engineer"},
        {"stage": "Monitoring", "task": "Monitor prediction quality, drift and business outcomes.", "role": "ML Engineer / Data Scientist"},
    ],
    "Deep Learning": [
        {"stage": "Problem framing", "task": "Define defect types, acceptable error rates and inspection workflow.", "role": "Product Owner / Domain Expert"},
        {"stage": "Data", "task": "Collect, label and split representative product images.", "role": "Data Engineer / Domain Expert"},
        {"stage": "Model", "task": "Train and evaluate an image model; test false negatives and false positives.", "role": "Data Scientist"},
        {"stage": "Deployment", "task": "Integrate inference with the camera or inspection station.", "role": "ML Engineer"},
        {"stage": "Monitoring", "task": "Review drift, missed defects and newly occurring defect types.", "role": "ML Engineer / Quality Lead"},
    ],
    "Generative AI": [
        {"stage": "Problem framing", "task": "Define answer format, grounding rules, quality and privacy boundaries.", "role": "Product Owner / Business Analyst"},
        {"stage": "Data", "task": "Prepare, clean and permission-check source text or knowledge documents.", "role": "Data Engineer / Knowledge Owner"},
        {"stage": "Model", "task": "Select model and prompt; test with representative examples and guardrails.", "role": "AI Engineer"},
        {"stage": "Deployment", "task": "Integrate model/API with the workflow and access controls.", "role": "AI Engineer"},
        {"stage": "Monitoring", "task": "Review hallucinations, feedback, cost, latency and document freshness.", "role": "AI Engineer / Product Owner"},
    ],
}


def build_report_rows(requirements: List[Requirement]) -> List[dict]:
    rows = []
    for req in requirements:
        category, reasons = classify(req)
        risk = {
            "No AI (Rules/Code)": "Incorrect rules, edge cases or input validation may cause errors.",
            "Analytics/BI": "Incorrect data, KPI definitions or stale refreshes can mislead decisions.",
            "Classical ML": "Bias, data leakage, drift and false predictions may affect decisions.",
            "Deep Learning": "Label quality, class imbalance, drift and false negatives may affect inspection.",
            "Generative AI": "Hallucinations, privacy leakage and ungrounded responses are key risks.",
        }[category]
        next_step = {
            "No AI (Rules/Code)": "Write the rule, validate edge cases and add unit tests.",
            "Analytics/BI": "Agree KPI definitions and create a validated reporting dataset.",
            "Classical ML": "Define target and metric; inspect the historical dataset and build a baseline.",
            "Deep Learning": "Collect and label representative images; establish a baseline and evaluation set.",
            "Generative AI": "Prepare approved source content and test a grounded prototype with evaluation questions.",
        }[category]
        rows.append({
            "id": req.id,
            "requirement": req.name,
            "decision": category,
            "reasons": " | ".join(reasons),
            "risks": risk,
            "first_next_step": next_step,
        })
    return rows


def write_csv_report(rows: List[dict], path: str = "report.csv") -> None:
    fieldnames = ["id", "requirement", "decision", "reasons", "risks", "first_next_step"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_lifecycle(requirements: List[Requirement]) -> None:
    print("\\nLIFECYCLE MAP (for non-rule recommendations)")
    for req in requirements:
        category, _ = classify(req)
        if category == "No AI (Rules/Code)":
            continue
        print(f"\\n- {req.name} [{category}]")
        for item in LIFECYCLE[category]:
            print(f"  {item['stage']}: {item['task']} (Role: {item['role']})")


def main() -> None:
    rows = build_report_rows(REQUIREMENTS)
    print("AI SUITABILITY ADVISOR")
    print("=" * 70)
    for row in rows:
        print(f"{row['id']}. {row['requirement']} -> {row['decision']}")
        print(f"   Reasons: {row['reasons']}")
        print(f"   Risk: {row['risks']}")
        print(f"   Next step: {row['first_next_step']}")
    write_csv_report(rows)
    print("\\nCSV report written to report.csv")
    print_lifecycle(REQUIREMENTS)


if __name__ == "__main__":
    main()
