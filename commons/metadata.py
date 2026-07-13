import json
from pathlib import Path

METADATA_PATH = Path(__file__).with_name("metadata.json")


def load_db_context() -> str:
    """The whole schema: types, keys, descriptions. For the DB agent's system prompt."""
    return METADATA_PATH.read_text(encoding="utf-8")


def table_columns() -> str:
    """Table and column names only -- enough for the router to tell a DB question from a web one.
    """
    tables = json.loads(load_db_context())["metadata"]["tables"]
    return "\n".join(
        f"  {table['name']}: {', '.join(column['name'] for column in table['columns'])}"
        for table in tables
    )
