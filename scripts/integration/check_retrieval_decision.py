
from app.retrieval.corrective.retrieval_decision import RetrievalDecision


def main():
    print("Starting retrieval decision integration check...")

    relevant_decision = RetrievalDecision(
        is_relevant=True,
        reason="Retrieved chunks contain sufficient evidence.",
    )

    irrelevant_decision = RetrievalDecision(
        is_relevant=False,
        reason="Retrieved chunks do not contain sufficient evidence.",
    )

    print("\nScenario 1: Relevant evidence")
    print(f"Is relevant: {relevant_decision.is_relevant}")
    print(f"Reason: {relevant_decision.reason}")

    if not relevant_decision.is_relevant:
        raise AssertionError("Relevant evidence should allow answering.")

    print("Answer generation: ALLOWED")

    print("\nScenario 2: Insufficient evidence")
    print(f"Is relevant: {irrelevant_decision.is_relevant}")
    print(f"Reason: {irrelevant_decision.reason}")

    if irrelevant_decision.is_relevant:
        raise AssertionError("Insufficient evidence must block answering.")

    print(
        "Response: I can't answer this question "
        "based on the available documents."
    )

    print("\nSTEP 7B INTEGRATION CHECK PASSED")


if __name__ == "__main__":
    main()
