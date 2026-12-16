"""Unit tests: the read-only SQLite MCP resolves the DB from config.yaml.

Guards against the satellite stub trap: a clone's tracked data/metadata.db is
a 0-byte placeholder; the MCP must follow config's absolute path instead.
"""

import importlib.util
import pathlib

import pytest

# The read-only SQLite MCP tool imports the `mcp` SDK, which is an optional dev
# dependency (not in pyproject). Skip this test where mcp isn't installed (e.g. CI)
# rather than fail collection.
pytest.importorskip("mcp")

_MOD = pathlib.Path(__file__).resolve().parents[1] / "tools" / "mcp_sqlite_readonly.py"
_spec = importlib.util.spec_from_file_location("mcp_sqlite_readonly", _MOD)
assert _spec is not None and _spec.loader is not None
mcp_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mcp_mod)


def test_config_absolute_db_path_wins(tmp_path):
    canonical_db = tmp_path / "elsewhere" / "metadata.db"
    canonical_db.parent.mkdir()
    canonical_db.write_bytes(b"x")
    (tmp_path / "config.yaml").write_text(
        f"library:\n  database_path: {canonical_db.as_posix()}\n", encoding="utf-8"
    )
    dbs = mcp_mod._load_db_map(root=tmp_path)
    assert dbs["metadata"] == canonical_db.resolve()
    assert dbs["enrichment"] == (canonical_db.parent / "ai_genre_enrichment.db").resolve()


def test_relative_config_path_resolves_against_root(tmp_path):
    (tmp_path / "config.yaml").write_text(
        "library:\n  database_path: data/metadata.db\n", encoding="utf-8"
    )
    dbs = mcp_mod._load_db_map(root=tmp_path)
    assert dbs["metadata"] == (tmp_path / "data" / "metadata.db").resolve()


def test_missing_config_falls_back_to_default(tmp_path):
    dbs = mcp_mod._load_db_map(root=tmp_path)
    assert dbs["metadata"] == (tmp_path / "data" / "metadata.db").resolve()
    assert dbs["enrichment"] == (tmp_path / "data" / "ai_genre_enrichment.db").resolve()


def test_env_override_still_wins(tmp_path, monkeypatch):
    override = tmp_path / "other.db"
    monkeypatch.setenv("SQLITE_RO_DBS", f'{{"metadata": "{override.as_posix()}"}}')
    dbs = mcp_mod._load_db_map(root=tmp_path)
    assert dbs["metadata"] == override.resolve()


# ------------------------------ read-only guarantee ------------------------------

@pytest.fixture()
def ro_db(tmp_path, monkeypatch):
    import sqlite3

    path = tmp_path / "t.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE x (a INTEGER)")
    con.execute("INSERT INTO x VALUES (1)")
    con.commit()
    con.close()
    monkeypatch.setattr(mcp_mod, "_DBS", {"metadata": path.resolve()})
    return path


def test_trivial_query_is_answered(ro_db):
    assert "1 row(s)" in mcp_mod.run_query("metadata", "SELECT a FROM x")


def test_connection_itself_rejects_writes(ro_db):
    import sqlite3

    con = mcp_mod._connect("metadata")
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            con.execute("INSERT INTO x VALUES (2)")
    finally:
        con.close()


def test_write_statements_are_refused_and_leave_the_db_unchanged(ro_db):
    import sqlite3

    for sql in ("INSERT INTO x VALUES (2)", "DELETE FROM x", "DROP TABLE x"):
        with pytest.raises(mcp_mod.ToolError, match="read-only"):
            mcp_mod.run_query("metadata", sql)
    with pytest.raises(mcp_mod.ToolError):  # chained second statement
        mcp_mod.run_query("metadata", "SELECT 1; DELETE FROM x")
    con = sqlite3.connect(ro_db)
    assert con.execute("SELECT count(*) FROM x").fetchone()[0] == 1
    con.close()


def test_sql_errors_reach_the_caller_as_messages(ro_db):
    with pytest.raises(mcp_mod.ToolError, match="no such column"):
        mcp_mod.run_query("metadata", "SELECT nope FROM x")
