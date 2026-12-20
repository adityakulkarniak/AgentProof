
import asyncio
import json

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_ollama import ChatOllama

from agentproof.config import settings
from agentproof.ai.tools.ticket_tools import get_ticket


# --------------------------------------------------
# 1. Configure the local Ollama model
# --------------------------------------------------

model = ChatOllama(
    model=settings.ollama_model,
    base_url=settings.ollama_base_url,
    temperature=0,
    num_predict=512,
)

# Register our reusable application tool.
model_with_tools = model.bind_tools([get_ticket])


# --------------------------------------------------
# 2. Run the tool-calling conversation
# --------------------------------------------------

async def main():

    customer_message = input(
        "\nWhat would you like the AgentProof assistant to do? "
    )

    messages = [
        SystemMessage(
            content=(
                "You are AgentProof, an AI customer-support assistant. "
                "You can retrieve existing support tickets using the "
                "get_ticket tool. "
                "When the user asks about a specific ticket, use the tool "
                "to retrieve the actual database record before answering. "
                "Never invent ticket information. "
                "If a ticket is not found, say so. "
                "Do not claim a database lookup succeeded unless you "
                "received a successful tool result. "
                "Do not perform operations other than reading tickets."
            )
        ),
        HumanMessage(content="/no_think " + customer_message),
    ]

    print("\n--- INITIAL AI RESPONSE ---")

    ai_response = await model_with_tools.ainvoke(messages)
    messages.append(ai_response)

    print(ai_response.content)

    # --------------------------------------------------
    # 3. Execute requested tools
    # --------------------------------------------------

    max_tool_rounds = 3

    for round_number in range(max_tool_rounds):

        tool_calls = ai_response.tool_calls

        if not tool_calls:
            break

        print("\n--- TOOL CALL REQUESTS ---")
        print(f"Number of requested tools: {len(tool_calls)}")

        for tool_call in tool_calls:

            print(f"\nRequested tool: {tool_call['name']}")
            print(f"Requested arguments: {tool_call['args']}")

            if tool_call["name"] == get_ticket.name:

                print("\n[Tool executing] Looking up PostgreSQL ticket")

                tool_result = await get_ticket.ainvoke(
                    tool_call["args"]
                )

            else:
                tool_result = json.dumps({
                    "error": "This tool is not authorized."
                })

            print("\n--- TOOL RESULT ---")
            print(tool_result)

            messages.append(
                ToolMessage(
                    content=tool_result,
                    tool_call_id=tool_call["id"],
                )
            )

        # Ask the model to interpret the tool result.
        ai_response = await model_with_tools.ainvoke(messages)
        messages.append(ai_response)

    # --------------------------------------------------
    # 4. Display final response
    # --------------------------------------------------

    print("\n--- FINAL AGENTPROOF RESPONSE ---")
    print(ai_response.content)

    print("\n--- FINAL RESPONSE TYPE ---")
    print(type(ai_response).__name__)

    if ai_response.usage_metadata:
        print("\n--- FINAL TOKEN USAGE ---")
        print(ai_response.usage_metadata)


if __name__ == "__main__":
    asyncio.run(main())
