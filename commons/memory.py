import sqlite3
import json
from contextlib import closing
from langgraph.checkpoint.sqlite import SqliteSaver

DB_PATH = "checkpoints.sqlite"


def connect(db_path: str = DB_PATH) -> sqlite3.Connection:
    return sqlite3.connect(db_path, check_same_thread=False)


def get_checkpointer(db_path: str = DB_PATH) -> SqliteSaver:
    """Checkpointer for graph state; same thread_id resumes across runs."""
    return SqliteSaver(connect(db_path))

def init_db(db_path: str = DB_PATH) -> None:
    """Create the messages table if it does not exist."""
    with closing(connect(db_path)) as conn, conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                message_id TEXT PRIMARY KEY,
                thread_id  TEXT NOT NULL,
                user_id    TEXT,
                route      TEXT,
                role       TEXT NOT NULL,
                content    TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )
        # A table created before `route` existed keeps its rows; they just carry a NULL route.
        columns = {row[1] for row in conn.execute("PRAGMA table_info(messages)")}
        if "route" not in columns:
            conn.execute("ALTER TABLE messages ADD COLUMN route TEXT")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_messages_thread ON messages(thread_id)"
        )


def _message_to_text(message) -> str:
    """Text plus any tool call: the args (e.g. the SQL) live in `tool_calls`, not `content`."""
    content = message.content
    if not isinstance(content, str):  # content can be a list of blocks
        content = json.dumps(content)
    calls = getattr(message, "tool_calls", None)
    if calls:
        rendered = json.dumps([{"name": c["name"], "args": c["args"]} for c in calls])
        content = f"{content} {rendered}".strip()
    return content


def log_messages(
    config: dict, messages: list, route: str | None = None, db_path: str = DB_PATH
) -> None:
    """Store new messages; dedup by message_id, so re-logging state is safe.

    The first write wins, and log_interaction orders the passes so that it is the right one: a
    human turn is logged before any route sees it, so it keeps route NULL -- the user speaks to
    the root, not to a specialist.
    """
    cfg = config["configurable"]
    thread_id = cfg.get("thread_id")
    user_id = cfg.get("user_id")
    with closing(connect(db_path)) as conn, conn:
        for m in messages:
            text = _message_to_text(m)
            conn.execute(
                """
                INSERT OR IGNORE INTO messages
                    (message_id, thread_id, user_id, route, role, content)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (m.id, thread_id, user_id, route, m.type, text),
            )


def log_interaction(config: dict, values: dict, db_path: str = DB_PATH) -> None:
    """Log the conversation plus each route's own work (its tool calls and results).

    The routes' detail lives only in `route_messages`, which SummarizationMiddleware compacts over
    time -- and in sub_agents deepagents drops the node's `messages` entirely. Writing every turn
    captures it before either happens. Overlapping messages dedup on message_id.

    Insertion order is the reading order: every row shares one `datetime('now')`, so rowid is the
    tiebreak. Question, then the route's tool calls, then the reply they produced.
    """
    messages = values.get("messages", [])
    log_messages(config, [m for m in messages if m.type == "human"], db_path=db_path)
    for route, route_messages in (values.get("route_messages") or {}).items():
        log_messages(config, route_messages, route=route, db_path=db_path)
    log_messages(config, messages, db_path=db_path)


def list_messages(session_id: str, db_path: str = DB_PATH) -> list:
    """Return all messages for one session, oldest first."""
    with closing(connect(db_path)) as conn:
        return conn.execute(
            """
            SELECT route, role, content, created_at
            FROM messages WHERE thread_id = ? ORDER BY created_at, rowid
            """,
            (session_id,),
        ).fetchall()


def search(text: str, db_path: str = DB_PATH) -> list:
    """Find messages whose content contains `text` (case-insensitive)."""
    with closing(connect(db_path)) as conn:
        return conn.execute(
            """
            SELECT thread_id, route, role, content, created_at
            FROM messages WHERE content LIKE ? ORDER BY created_at
            """,
            (f"%{text}%",),
        ).fetchall()


def get_sessions(db_path: str = DB_PATH) -> list:
    """List every session with its message count and last activity."""
    with closing(connect(db_path)) as conn:
        return conn.execute(
            """
            SELECT thread_id, user_id, COUNT(*) AS n, MAX(created_at) AS last_at
            FROM messages GROUP BY thread_id, user_id ORDER BY last_at DESC
            """
        ).fetchall()


if __name__ == "__main__":
    import sys

    init_db()
    if len(sys.argv) >= 3 and sys.argv[1] == "search":
        for thread_id, route, role, content, created_at in search(sys.argv[2]):
            print(f"[{created_at}] ({thread_id[:8]}) [{route or '-'}] {role}: {content}")
    elif len(sys.argv) >= 3 and sys.argv[1] == "messages":
        for route, role, content, created_at in list_messages(sys.argv[2]):
            print(f"[{created_at}] [{route or '-'}] {role}: {content}")
    else:
        for thread_id, user_id, n, last_at in get_sessions():
            print(f"{thread_id}  user={user_id}  messages={n}  last={last_at}")