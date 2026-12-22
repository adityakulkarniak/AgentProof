
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentproof.db.database import SessionLocal
from agentproof.evaluation.evaluators import evaluate_deterministic
from agentproof.evaluation.judge import EvaluationJudge
from agentproof.retrieval.service import retrieve_chunks
from agentproof.services.ai_service import AIService


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "support_cases.json"
)

REPORT_PATH = (
    PROJECT_ROOT / "reports" / "evaluation" / "latest.json"
)


def load_cases() -> list[dict[str, Any]]:
    """Load the evaluation dataset from JSON."""

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        cases = json.load(file)

    if not isinstance(cases, list) or not cases:
        raise ValueError("The evaluation dataset must be a non-empty list.")

    return cases


def retrieve_evaluation_evidence(question: str) -> list[str]:
    """Retrieve evidence text for the independent LLM judge."""

    with SessionLocal() as db:
        chunks = retrieve_chunks(
            db=db,
            question=question,
            top_k=3,
        )

    return [
        (
            f"Source: {chunk.source}\n"
            f"Content:\n{chunk.content}"
        )
        for chunk in chunks
    ]


def save_report(report: dict[str, Any]) -> None:
    """Save the complete evaluation report as JSON."""

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)


def print_summary(report: dict[str, Any]) -> None:
    """Print a readable evaluation summary."""

    print("\n========== AGENTPROOF EVALUATION ==========")

    print(f"Total cases: {report['total_cases']}")
    print(f"Passed:      {report['passed']}")
    print(f"Failed:      {report['failed']}")

    if report["total_cases"]:
        pass_rate = (
            report["passed"] / report["total_cases"]
        ) * 100
        print(f"Pass rate:   {pass_rate:.1f}%")

    print("\n---------------- CASE RESULTS ----------------")

    for result in report["results"]:
        status = "PASS" if result["passed"] else "FAIL"

        print(
            f"{status} | {result['case_id']}"
        )

        if result.get("error"):
            print(f"       Error: {result['error']}")
            continue

        failed_checks = [
            name
            for name, passed in result["checks"].items()
            if not passed
        ]

        if failed_checks:
            print(
                "       Failed checks: "
                + ", ".join(failed_checks)
            )

        judge = result.get("judge")

        if judge:
            print(
                "       Judge: "
                f"relevance={judge['relevance_score']}/5, "
                f"groundedness={judge['groundedness_score']}/5"
            )

    print("\nReport saved to:")
    print(REPORT_PATH)

    print("============================================\n")


async def run_evaluation() -> dict[str, Any]:
    """Execute all evaluation cases against the real support agent."""

    cases = load_cases()

    service = AIService()
    judge = EvaluationJudge()

    results = []

    for index, case in enumerate(cases, start=1):
        print(
            f"\n[{index}/{len(cases)}] "
            f"Evaluating {case['id']}: {case['message']}"
        )

        try:
            response = await service.generate_response(
                case["message"]
            )

            judge_result = None

            if response.rag_used:
                evidence = retrieve_evaluation_evidence(
                    case["message"]
                )

                judge_result = await judge.evaluate(
                    question=case["message"],
                    answer=response.answer,
                    expected_facts=case["expected_facts"],
                    evidence=evidence,
                )

            result = evaluate_deterministic(
                case=case,
                response=response,
                judge_result=judge_result,
            )

            results.append(result)

            print(
                "Result:",
                "PASS" if result["passed"] else "FAIL",
            )

        except Exception as exc:
            results.append(
                {
                    "case_id": case["id"],
                    "question": case["message"],
                    "passed": False,
                    "error": str(exc),
                }
            )

            print(f"Result: FAIL ({exc})")

    passed = sum(
        1 for result in results if result["passed"]
    )

    report = {
        "project": "AgentProof",
        "evaluation_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "local Ollama model configured in AgentProof",
        "total_cases": len(cases),
        "passed": passed,
        "failed": len(cases) - passed,
        "pass_rate": round(
            (passed / len(cases)) * 100,
            2,
        ),
        "results": results,
    }

    save_report(report)
    print_summary(report)

    return report


if __name__ == "__main__":
    asyncio.run(run_evaluation())
