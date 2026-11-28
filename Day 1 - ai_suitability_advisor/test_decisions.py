"""Small assert-based tests for the advisor decision rules."""
from ai_suitability_advisor import REQUIREMENTS, classify

by_id = {req.id: req for req in REQUIREMENTS}

assert classify(by_id[1])[0] == "No AI (Rules/Code)", "PAN format validation should use rules."
assert classify(by_id[5])[0] == "No AI (Rules/Code)", "GST calculation should use deterministic rules."
assert classify(by_id[8])[0] == "No AI (Rules/Code)", "Sorting invoice amounts should not need AI."
assert classify(by_id[4])[0] == "Deep Learning", "Photo defect detection should use Deep Learning."
assert classify(by_id[2])[0] == "Classical ML", "Churn prediction should use Classical ML."
assert classify(by_id[3])[0] == "Generative AI", "Email summarization should use Generative AI."
assert classify(by_id[7])[0] == "Generative AI", "Policy Q&A should use Generative AI."
assert classify(by_id[9])[0] == "Analytics/BI", "KPI dashboards should use Analytics/BI."

print("All tests passed.")
