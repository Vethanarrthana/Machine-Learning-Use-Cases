"""Simple assert-based tests for the AI Suitability Advisor."""

from advisor import REQUIREMENTS, decide, lifecycle_for

BY_NAME = {item.name: item for item in REQUIREMENTS}


def run_tests():
    assert decide(BY_NAME["GST calculation"])["decision"] == "No AI"
    assert decide(BY_NAME["PAN number validation"])["decision"] == "No AI"
    assert decide(BY_NAME["Product photo defect detection"])["decision"] == "Deep Learning"
    assert decide(BY_NAME["Customer cancellation prediction"])["decision"] == "Classical ML"
    assert decide(BY_NAME["Support email summarisation"])["decision"] == "Generative AI"
    assert decide(BY_NAME["Monthly sales dashboard"])["decision"] == "Analytics/BI"

    # Every AI-suitable requirement receives all five lifecycle stages.
    for requirement in REQUIREMENTS:
        category = decide(requirement)["decision"]
        if category != "No AI":
            stages = lifecycle_for(requirement, category)
            assert len(stages) == 5
            assert [stage["stage"] for stage in stages] == [
                "Problem framing", "Data", "Model", "Deployment", "Monitoring"
            ]

    print("All tests passed.")


if __name__ == "__main__":
    run_tests()
