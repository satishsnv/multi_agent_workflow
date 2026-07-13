from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_tavily import TavilySearch

load_dotenv()


# name="search_tool" so it matches the key ApprovalMiddleware gates on.
search_tool = TavilySearch(
    name="search_tool",
    max_results=2,
    description=(
        "Search the web for up-to-date information. Use this for questions about "
        "current events, recent facts, or anything that may have changed after your "
        "training cutoff, instead of answering from memory."
    ),
)


@tool
def execute_sql(query: str) -> str:
    """Execute a SQL query and return the results."""
    print(f"\nSQL: {query}")
    return "No data found."


search_tools = [search_tool]
query_tools = [execute_sql]
