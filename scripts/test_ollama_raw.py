
import asyncio
import json

from langchain_ollama import ChatOllama

from agentproof.ai.prompts import build_classification_prompt
from agentproof.config import settings
from agentproof.schemas.ai import AIClassification


async def main():
    model = ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=0,
        num_predict=512,
        format="json",
    )

    prompt = build_classification_prompt()

    message = (
        "A customer cannot log in to their account. "
        "They have forgotten their password. "
        "Classify this issue and suggest a safe next step."
    )

    prompt_value = await prompt.ainvoke(
        {"message": message}
    )

    print("SENDING JSON-MODE CLASSIFICATION REQUEST...\n")

    response = await model.ainvoke(prompt_value)

    print("MODEL:", settings.ollama_model)

    print("\nRAW MODEL CONTENT:")
    print(repr(response.content))

    print("\nVALIDATING JSON WITH PYDANTIC...")

    try:
        classification = AIClassification.model_validate(
            json.loads(response.content)
        )

        print("\nPYDANTIC VALIDATION: SUCCESS")
        print(classification.model_dump_json(indent=2))

    except (json.JSONDecodeError, ValueError) as exc:
        print("\nPYDANTIC VALIDATION: FAILED")
        print("ERROR:", str(exc))

    print("\nRESPONSE METADATA:")
    print(response.response_metadata)

    print("\nUSAGE:")
    print(response.usage_metadata)


if __name__ == "__main__":
    asyncio.run(main())
