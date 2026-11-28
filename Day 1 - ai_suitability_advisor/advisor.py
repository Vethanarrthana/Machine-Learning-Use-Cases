"""
AI Suitability Advisor
A rule-based decision helper that recommends the simplest suitable approach.
No machine-learning model is trained by this project; it classifies requirements.
"""

from dataclasses import dataclass
from typing import List, Dict, Any
import csv


# Categories are based on the nature of the problem:
# No AI: deterministic rules/calculations are sufficient.
# Analytics/BI: summarise historical data to support human decisions.
# Classical ML: learn patterns from structured or engineered features.
# Deep Learning: learn complex patterns from large/unstructured data such as images.
# Generative AI: understand and/or generate natural-language or other content.

@dataclass
class Requirement:
    requirement_id: int
    name: str
    description: str
    fixed_rules_possible: bool
    needs_learning_from_data: bool
    unstructured_input: bool
    needs_generated_content: bool
    data_available: bool
    historical_data: bool
    prediction_or_pattern: bool
    high_complexity_perception: bool


REQUIREMENTS: List[Requirement] = [
    Requirement(1, "PAN number validation",
                "Check whether a PAN follows the required format.",
                True, False, False, False, True, False, False, False),
    Requirement(2, "Customer cancellation prediction",
                "Predict which customers may cancel next month.",
                False, True, False, False, True, True, True, False),
    Requirement(3, "Support email summarisation",
                "Create a short summary of long support emails.",
                False, True, True, True, True, False, False, False),
    Requirement(4, "Product photo defect detection",
                "Identify scratches or defects in product photographs.",
                False, True, True, False, True, True, True, True),
    Requirement(5, "GST calculation",
                "Calculate GST using invoice amount and applicable rate.",
                True, False, False, False, True, False, False, False),
    Requirement(6, "Weekly product demand forecasting",
                "Forecast product demand for the coming weeks.",
                False, True, False, False, True, True, True, False),
    Requirement(7, "HR policy PDF question answering",
                "Answer employee questions using the HR policy PDF.",
                False, True, True, True, True, False, False, False),
    Requirement(8, "Sort invoices by amount",
                "Sort invoice records from highest to lowest amount.",
                True, False, False, False, True, False, False, False),
    Requirement(9, "Monthly sales dashboard",
                "Show monthly revenue, sales trends and regional KPIs.",
                True, False, False, False, True, True, False, False),
    Requirement(10, "Customer feedback categorisation",
                "Classify feedback as delivery, quality, pricing or service.",
                False, True, True, False, True, True, True, False),
]


AI_CATEGORIES = {"Analytics/BI", "Classical ML", "Deep Learning", "Generative AI"}


def decide(requirement: Requirement) -> Dict[str, Any]:
    """Return a category and transparent reasons for the recommendation."""
    reasons = []

    if (requirement.fixed_rules_possible and not requirement.needs_learning_from_data
            and not requirement.historical_data):
        category = "No AI"
        reasons.append("The task is deterministic and can be handled with fixed rules or code.")
        reasons.append("A trained model would add unnecessary complexity.")
    elif requirement.needs_generated_content:
        category = "Generative AI"
        reasons.append("The requirement needs natural-language understanding or generated content.")
        reasons.append("A language model can summarise or retrieve answers from source documents.")
    elif requirement.high_complexity_perception and requirement.unstructured_input:
        category = "Deep Learning"
        reasons.append("The task requires learning complex visual patterns from image data.")
        reasons.append("Deep neural networks are suitable for image recognition and defect detection.")
    elif requirement.historical_data and requirement.prediction_or_pattern:
        category = "Classical ML"
        reasons.append("Historical examples can be used to learn patterns and make predictions or classifications.")
        reasons.append("Structured features or engineered text features can be used by conventional ML models.")
    elif requirement.historical_data:
        category = "Analytics/BI"
        reasons.append("The main goal is to summarise historical data and display trends or KPIs.")
        reasons.append("Dashboards and aggregations are more suitable than a predictive model.")
    else:
        category = "No AI"
        reasons.append("The available requirement does not justify a learning or generative system.")
        reasons.append("Start with transparent rules and reassess if the business need changes.")

    if not requirement.data_available and category in AI_CATEGORIES:
        reasons.append("Required data is not yet available; a data collection plan is a prerequisite.")
    elif requirement.data_available and category in AI_CATEGORIES:
        reasons.append("Relevant data is reported as available, but its quality and representativeness must be checked.")

    return {"decision": category, "reasons": reasons}


def lifecycle_for(requirement: Requirement, decision: str) -> List[Dict[str, str]]:
    """Return five practical lifecycle stages for AI/analytics-suitable work."""
    if decision not in AI_CATEGORIES:
        return []

    plans = {
        "Classical ML": [
            ("Problem framing", "Define target, prediction horizon and success metric.", "Product Owner"),
            ("Data", "Collect and clean historical customer or sales records; check label quality.", "Data Engineer"),
            ("Model", "Train a baseline model and compare it with a validation set.", "Data Scientist"),
            ("Deployment", "Expose predictions through a scheduled batch job or API.", "ML Engineer"),
            ("Monitoring", "Track model quality, drift and business outcomes; plan retraining.", "MLOps Engineer"),
        ],
        "Deep Learning": [
            ("Problem framing", "Define defect classes, acceptable false alarms and inspection speed.", "Product Owner"),
            ("Data", "Collect, label and split representative product images.", "Data Engineer"),
            ("Model", "Train and evaluate an image-classification or object-detection model.", "Deep Learning Engineer"),
            ("Deployment", "Integrate the model into the photo inspection workflow.", "ML Engineer"),
            ("Monitoring", "Review missed defects, false positives and changes in camera conditions.", "MLOps Engineer"),
        ],
        "Generative AI": [
            ("Problem framing", "Define the user, supported content and acceptable answer quality.", "Product Owner"),
            ("Data", "Prepare approved emails or policy documents; remove sensitive information.", "Data Engineer"),
            ("Model", "Build a prompt or retrieval-augmented generation flow and evaluate grounded answers.", "AI Engineer"),
            ("Deployment", "Integrate the assistant with the support or HR application.", "AI Engineer"),
            ("Monitoring", "Review hallucinations, answer usefulness, latency and privacy incidents.", "AI Engineer"),
        ],
        "Analytics/BI": [
            ("Problem framing", "Agree on KPI definitions, audience and reporting frequency.", "Business Analyst"),
            ("Data", "Connect, clean and validate sales data sources.", "Data Analyst"),
            ("Model", "Create aggregations, measures and trend calculations.", "BI Developer"),
            ("Deployment", "Publish the dashboard with role-based access.", "BI Developer"),
            ("Monitoring", "Check refresh failures, data quality and KPI relevance.", "Data Analyst"),
        ],
    }
    return [
        {"stage": stage, "task": task, "role": role}
        for stage, task, role in plans[decision]
    ]


def risk_for(requirement: Requirement, decision: str) -> str:
    risks = {
        "No AI": "Incorrect business rules or invalid input may produce incorrect results; validate edge cases.",
        "Analytics/BI": "Incorrect, delayed or inconsistent source data can mislead business decisions.",
        "Classical ML": "Biased labels, data leakage, class imbalance or model drift can reduce prediction quality.",
        "Deep Learning": "Insufficient image variety, poor labels and changing lighting/camera conditions can cause missed defects.",
        "Generative AI": "Hallucinations, outdated source documents, privacy leakage and unsupported answers are key risks.",
    }
    risk = risks[decision]
    if decision in AI_CATEGORIES and not requirement.data_available:
        risk += " Data availability is an additional blocker."
    return risk


def first_next_step(requirement: Requirement, decision: str) -> str:
    steps = {
        "No AI": "Write and test the business rules, input validation and edge cases.",
        "Analytics/BI": "Confirm KPI definitions and profile the available historical data.",
        "Classical ML": "Define the target variable and inspect labelled historical data.",
        "Deep Learning": "Collect representative images and create a clear defect-labelling guide.",
        "Generative AI": "Prepare approved sample content and define a small answer-quality test set.",
    }
    return steps[decision]


def build_report(requirements: List[Requirement]) -> List[Dict[str, str]]:
    report = []
    for req in requirements:
        result = decide(req)
        report.append({
            "id": str(req.requirement_id),
            "requirement": req.name,
            "decision": result["decision"],
            "reasons": " ".join(result["reasons"]),
            "risks": risk_for(req, result["decision"]),
            "first_next_step": first_next_step(req, result["decision"]),
        })
    return report


def write_csv_report(report: List[Dict[str, str]], filename: str = "suitability_report.csv") -> None:
    if not report:
        raise ValueError("Cannot write a report with no requirements.")
    fieldnames = list(report[0].keys())
    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report)


def print_results(requirements: List[Requirement]) -> None:
    print("\nAI SUITABILITY ADVISOR")
    print("=" * 72)
    for req in requirements:
        result = decide(req)
        print(f"\n{req.requirement_id}. {req.name}")
        print(f"   Decision: {result['decision']}")
        for reason in result["reasons"]:
            print(f"   - {reason}")
        print(f"   Risk: {risk_for(req, result['decision'])}")
        print(f"   Next step: {first_next_step(req, result['decision'])}")

        lifecycle = lifecycle_for(req, result["decision"])
        if lifecycle:
            print("   Lifecycle:")
            for item in lifecycle:
                print(f"     {item['stage']} | {item['role']}: {item['task']}")


if __name__ == "__main__":
    print_results(REQUIREMENTS)
    report = build_report(REQUIREMENTS)
    write_csv_report(report)
    print("\nCSV report created: suitability_report.csv")
