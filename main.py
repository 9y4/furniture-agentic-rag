import json
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage

from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv(".env")

# Reuse the Day 8 RAG pipeline
from rag import retrieve

# Sample furniture catalog
products = {
    "nordic sofa": {
        "price": 1500,
        "currency": "SAR",
        "color": "beige",
        "material": "linen"
    },
    "classic sofa": {
        "price": 2800,
        "currency": "SAR",
        "color": "brown",
        "material": "leather"
    },
    "office chair": {
        "price": 450,
        "currency": "SAR",
        "color": "black",
        "material": "mesh"
    },
    "accent chair": {
        "price": 650,
        "currency": "SAR",
        "color": "green",
        "material": "velvet"
    }
}


# Tool 1: Existing RAG pipeline
@tool
def rag_search(question: str) -> str:
    """Search documents for furniture policies and general information."""

    print("\n[TOOL] RAG Search")

    results = retrieve(question)

    return "\n\n".join(
        f'Source: {r["source"]}\n{r["text"]}'
        for r in results
    )


# Tool 2: Product lookup
@tool
def product_lookup(product_name: str) -> str:
    """Find a named furniture product, its price, color and material."""

    print("\n[TOOL] Product Lookup")

    result = products.get(product_name.lower().strip())

    if result is None:
        return "Product not found."

    return json.dumps(result)


tools = [rag_search, product_lookup]

# Connect Gemini through LangChain
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
)

model = llm.bind_tools(tools)

system_prompt = """
You are a furniture assistant.

Use rag_search for policies and general information.
Use product_lookup for named product details.

Use tools before answering furniture questions.
Answer only using information returned by tools.
If information is missing, say it is unavailable.
"""


# Agent node
def agent(state: MessagesState):
    response = model.invoke(
        [SystemMessage(content=system_prompt)]
        + state["messages"]
    )

    return {"messages": [response]}


# Build LangGraph workflow
graph = StateGraph(MessagesState)

graph.add_node("agent", agent)
graph.add_node("tools", ToolNode(tools))

graph.add_edge(START, "agent")

graph.add_conditional_edges(
    "agent",
    tools_condition
)

graph.add_edge("tools", "agent")

app = graph.compile()


# Save workflow structure
with open("workflow.txt", "w") as f:
    f.write(app.get_graph().draw_mermaid())


# Test the agent
questions = [
    "What is the price of the Nordic Sofa?",
    "What is the furniture return policy?",
    "What is the warranty period?",
    "What is the price of the Office Chair and how long does delivery take?"
]

for question in questions:

    print("\n" + "=" * 50)
    print("Question:", question)

    result = app.invoke(
        {"messages": [HumanMessage(content=question)]},
        config={"recursion_limit": 12}
    )

    answer = result["messages"][-1].content
    if isinstance(answer, list):
        answer = " ".join(
            block.get("text", "")
            for block in answer
            if isinstance(block, dict)
            and block.get("type") == "text"
        )
    print("\nAnswer:", answer)

