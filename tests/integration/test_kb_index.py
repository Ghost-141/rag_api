"""Knowledge base index against a real pgvector Postgres: storage, version flips, tenant
isolation and hybrid search. Embeddings are a deterministic bag of words, so the test needs no
provider; the search SQL, indexes and folding are the real ones."""

import hashlib
import math
import re

import asyncio
import uuid

import asyncpg
import pytest
from fastapi import HTTPException
from starlette.requests import Request
from testcontainers.postgres import PostgresContainer

from app.routes.kb_routes import kb_tenant
from app.services import kb

pytestmark = pytest.mark.integration

WORD = re.compile(r"\w+")


class BagOfWords:
    """Hashes each word into one of KB_DIMENSIONS buckets and normalises the vector."""

    def _embed(self, text: str):
        vector = [0.0] * kb.KB_DIMENSIONS
        for word in WORD.findall(kb.fold(text)):
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % kb.KB_DIMENSIONS
            vector[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    async def aembed_documents(self, texts):
        return [self._embed(text) for text in texts]

    async def aembed_query(self, text):
        return self._embed(text)


EMBEDDER = BagOfWords()


def chunk(index, text, section="", kind="text", page=1):
    return kb.ChunkIn(
        chunk_index=index,
        kind=kind,
        section_path=section,
        page_start=page,
        page_end=page,
        text=text,
        embed_text=f"{section}\n\n{text}",
    )


DIRECTORY = [
    chunk(
        0,
        "| Team | Email | Phone |\n| --- | --- | --- |\n"
        "| Network Operations Centre (NOC) | noc@bdren.net.bd | +880 1711 000111 |\n"
        "| Service Desk | support@bdren.net.bd | +880 1711 000222 |",
        "1. Team directory",
        kind="table",
    ),
    chunk(1, "একাধিক প্রতিষ্ঠানে বিভ্রাট হলে ১৫ মিনিটের মধ্যে NOC-কে জানাতে হবে।", "2. Escalation"),
    chunk(2, "Annual leave is twenty days for permanent staff.", "3. Leave"),
]


@pytest.fixture(scope="module")
def pg_dsn():
    with PostgresContainer("pgvector/pgvector:pg17", driver=None) as pg:
        yield pg.get_connection_url().replace("postgresql+psycopg2://", "postgresql://")


@pytest.fixture
async def pool(pg_dsn):
    pool = await asyncpg.create_pool(pg_dsn)
    async with pool.acquire() as conn:
        await kb.ensure_schema(conn)
        await conn.execute("TRUNCATE kb.chunks")
    yield pool
    await pool.close()


async def index(pool, tenant, doc_id, version, chunks, activate=True):
    await kb.upsert_chunks(pool, EMBEDDER, tenant, doc_id, version, "BdREN contacts", "directory", chunks)
    if activate:
        await kb.activate(pool, tenant, doc_id, version)


async def test_finds_the_noc_row_by_keyword_and_meaning(pool):
    await index(pool, "bdren", "doc-1", 1, DIRECTORY)
    results = await kb.search(pool, EMBEDDER, "bdren", "NOC team email")
    assert results[0]["chunk_index"] == 0
    assert "noc@bdren.net.bd" in results[0]["text"]
    assert results[0]["section_path"] == "1. Team directory"


async def test_bangla_digits_match_ascii_digits(pool):
    await index(pool, "bdren", "doc-1", 1, DIRECTORY)
    results = await kb.search(pool, EMBEDDER, "bdren", "15 মিনিটের মধ্যে", k=1)
    assert results[0]["chunk_index"] == 1


async def test_an_institution_never_sees_another_institutions_chunks(pool):
    await index(pool, "bdren", "doc-1", 1, DIRECTORY)
    await index(pool, "du", "doc-9", 1, [chunk(0, "Dhaka University library hours")])
    assert await kb.search(pool, EMBEDDER, "du", "NOC team email") == [] or all(
        r["doc_id"] == "doc-9" for r in await kb.search(pool, EMBEDDER, "du", "NOC team email")
    )
    tables = await pool.fetch(
        "SELECT tableoid::regclass::text AS part, count(*) FROM kb.chunks GROUP BY 1 ORDER BY 1"
    )
    assert sorted(row["part"] for row in tables) == sorted(
        [f"kb.{kb.partition_name('bdren')}", f"kb.{kb.partition_name('du')}"]
    )


async def test_a_new_version_is_hidden_until_activated_then_replaces_the_old(pool):
    await index(pool, "bdren", "doc-1", 1, DIRECTORY)
    updated = [chunk(0, "| Team | Email |\n| --- | --- |\n| NOC | noc-new@bdren.net.bd |", "Directory")]
    await index(pool, "bdren", "doc-1", 2, updated, activate=False)

    before = await kb.search(pool, EMBEDDER, "bdren", "NOC email")
    assert {r["version"] for r in before} == {1}

    assert await kb.activate(pool, "bdren", "doc-1", 2) == 1
    after = await kb.search(pool, EMBEDDER, "bdren", "NOC email")
    assert {r["version"] for r in after} == {2}
    assert await pool.fetchval("SELECT count(*) FROM kb.chunks WHERE version = 1") == 0


async def test_activating_a_version_with_no_chunks_changes_nothing(pool):
    await index(pool, "bdren", "doc-1", 1, DIRECTORY)
    assert await kb.activate(pool, "bdren", "doc-1", 7) == 0
    assert await pool.fetchval("SELECT count(*) FROM kb.chunks WHERE is_current") == 3


async def test_retried_uploads_overwrite_instead_of_duplicating(pool):
    await index(pool, "bdren", "doc-1", 1, DIRECTORY)
    await index(pool, "bdren", "doc-1", 1, DIRECTORY)
    assert await pool.fetchval("SELECT count(*) FROM kb.chunks") == 3


async def test_removing_a_document_drops_its_chunks(pool):
    await index(pool, "bdren", "doc-1", 1, DIRECTORY)
    assert await kb.remove_document(pool, "bdren", "doc-1") == 3
    assert await kb.search(pool, EMBEDDER, "bdren", "NOC") == []


async def test_search_uses_the_hnsw_index_at_realistic_size(pool):
    await index(pool, "bdren", "doc-1", 1, DIRECTORY)
    await pool.execute(
        """
        INSERT INTO kb.chunks (tenant_id, doc_id, version, chunk_index, kind, title, doc_type,
            text, search_text, embedding, tsv, is_current)
        SELECT 'bdren', 'bulk', 1, n, 'text', 'Bulk', 'other', 'row ' || n, 'row ' || n,
            (SELECT array_agg(random())::real[] FROM generate_series(1, $1) WHERE n > 0)
                ::vector::halfvec,
            to_tsvector('simple', 'row ' || n), true
        FROM generate_series(1, 2000) AS n
        """,
        kb.KB_DIMENSIONS,
    )
    await pool.execute("ANALYZE kb.chunks")
    vector = kb._vector(await EMBEDDER.aembed_query("noc"))
    rows = await pool.fetch(
        "EXPLAIN SELECT doc_id FROM kb.chunks WHERE tenant_id = 'bdren' AND is_current "
        f"ORDER BY embedding <=> '{vector}'::halfvec LIMIT 40"
    )
    plan = "\n".join(row[0] for row in rows)
    assert "Index Scan using" in plan and "embedding_idx" in plan, plan


async def test_renaming_updates_title_type_and_keyword_match(pool):
    await index(pool, "bdren", "doc-1", 1, DIRECTORY)
    assert await kb.rename_document(pool, "bdren", "doc-1", "Operations directory", "notice") == 3
    rows = await pool.fetch("SELECT DISTINCT title, doc_type FROM kb.chunks WHERE doc_id = 'doc-1'")
    assert [(r["title"], r["doc_type"]) for r in rows] == [("Operations directory", "notice")]
    found = await pool.fetchval(
        "SELECT count(*) FROM kb.chunks WHERE doc_id = 'doc-1' AND tsv @@ to_tsquery('simple', 'operations')"
    )
    assert found == 3
    assert await kb.rename_document(pool, "du", "doc-1", "Not theirs", None) == 0


async def test_lists_only_the_callers_document_ids(pool):
    await index(pool, "bdren", "doc-2", 1, DIRECTORY[:1])
    await index(pool, "bdren", "doc-1", 1, DIRECTORY, activate=False)
    await index(pool, "du", "doc-9", 1, [chunk(0, "Library hours")])
    assert await kb.list_document_ids(pool, "bdren") == ["doc-1", "doc-2"]
    assert await kb.list_document_ids(pool, "du") == ["doc-9"]
    assert await kb.list_document_ids(pool, "nobody") == []


def _request(user):
    request = Request({"type": "http", "headers": []})
    request.state.user = user
    return request


def test_kb_routes_need_a_kb_token_naming_the_tenant():
    assert kb_tenant(_request({"id": "kb:bdren", "scope": "kb", "tenant": "bdren"})) == "bdren"
    for user in [None, {"id": "user-1"}, {"scope": "kb"}, {"scope": "other", "tenant": "bdren"}]:
        with pytest.raises(HTTPException) as error:
            kb_tenant(_request(user))
        assert error.value.status_code == 403


SECTION = "Work From Home Policy › b) For employees down to Level-5"

POLICY = [
    chunk(0, "Employees must apply in writing to the General Manager before working from home.", SECTION, page=2),
    chunk(1, "Approved requests are reviewed by HR every quarter.", SECTION, page=3),
    chunk(2, "Annual leave is twenty days for permanent staff.", "c) Leave", page=4),
]


async def index_policy(pool, tenant, doc_id, chunks, doc_type="policy", version=1, activate=True):
    await kb.upsert_chunks(pool, EMBEDDER, tenant, doc_id, version, "Work From Home Policy", doc_type, chunks)
    if activate:
        await kb.activate(pool, tenant, doc_id, version)


async def test_a_section_split_across_chunks_comes_back_whole(pool):
    await index_policy(pool, "bdren", "wfh", POLICY)
    results = await kb.search(pool, EMBEDDER, "bdren", "reviewed by HR every quarter")
    top = results[0]
    assert top["section_path"] == SECTION
    assert top["text"] == POLICY[0].text + "\n\n" + POLICY[1].text
    assert (top["page_start"], top["page_end"]) == (2, 3)
    assert top["chunk_index"] == 1
    assert set(top) == {
        "doc_id", "version", "chunk_index", "kind", "title", "doc_type",
        "section_path", "page_start", "page_end", "text", "score",
    }


async def test_two_hits_in_one_section_return_it_once(pool):
    await index_policy(pool, "bdren", "wfh", POLICY)
    results = await kb.search(pool, EMBEDDER, "bdren", "employees apply General Manager reviewed HR quarter")
    sections = [(r["doc_id"], r["section_path"]) for r in results]
    assert sections.count(("wfh", SECTION)) == 1
    assert len(sections) == len(set(sections))


async def test_a_long_section_keeps_the_chunks_nearest_the_hit(pool, monkeypatch):
    monkeypatch.setattr(kb, "SECTION_CHARS", 120)
    body = [chunk(i, f"Filler paragraph number {i} " + "x" * 30, SECTION, page=i + 1) for i in range(6)]
    body[3] = chunk(3, "Probation staff need the CEO signature.", SECTION, page=4)
    await index_policy(pool, "bdren", "wfh", body)
    results = await kb.search(pool, EMBEDDER, "bdren", "probation CEO signature", k=1)
    assert len(results) == 1
    assert results[0]["text"] == body[2].text + "\n\n" + body[3].text
    assert (results[0]["page_start"], results[0]["page_end"]) == (3, 4)


async def test_merging_keeps_doc_type_filter_and_tenant_isolation(pool):
    await index_policy(pool, "bdren", "wfh", POLICY)
    await index_policy(pool, "bdren", "memo", [chunk(0, "HR reviewed the quarter budget.", SECTION)], "notice")
    await index_policy(pool, "du", "wfh", [chunk(0, "DU staff are reviewed by HR monthly.", SECTION, page=9)])

    filtered = await kb.search(pool, EMBEDDER, "bdren", "reviewed by HR quarter", doc_types=["notice"])
    assert [(r["doc_id"], r["text"]) for r in filtered] == [("memo", "HR reviewed the quarter budget.")]

    other = await kb.search(pool, EMBEDDER, "du", "reviewed by HR quarter")
    assert [(r["doc_id"], r["text"], r["page_start"]) for r in other] == [
        ("wfh", "DU staff are reviewed by HR monthly.", 9)
    ]


async def test_an_unactivated_version_is_not_merged_in(pool):
    await index_policy(pool, "bdren", "wfh", POLICY)
    draft = [chunk(0, "Draft rule nobody approved yet.", SECTION, page=2)] + POLICY[1:]
    await index_policy(pool, "bdren", "wfh", draft, version=2, activate=False)
    results = await kb.search(pool, EMBEDDER, "bdren", "reviewed by HR every quarter")
    top = results[0]
    assert top["version"] == 1
    assert "Draft rule" not in top["text"]
    assert top["text"] == POLICY[0].text + "\n\n" + POLICY[1].text


async def test_two_sections_with_the_same_heading_are_not_joined(pool):
    notes = [
        chunk(0, "Note: staff on probation cannot work from home.", "Note", page=1),
        chunk(1, "Leave is approved by the line manager.", "Leave", page=2),
        chunk(2, "Note: the canteen closes at three on Fridays.", "Note", page=5),
    ]
    await index_policy(pool, "bdren", "wfh", notes)
    results = await kb.search(pool, EMBEDDER, "bdren", "note probation canteen Fridays")
    notes_found = {
        r["chunk_index"]: (r["text"], r["page_start"], r["page_end"])
        for r in results
        if r["section_path"] == "Note"
    }
    assert notes_found == {
        0: (notes[0].text, 1, 1),
        2: (notes[2].text, 5, 5),
    }


async def test_every_matching_row_group_of_a_long_table_comes_back(pool, monkeypatch):
    monkeypatch.setattr(kb, "SECTION_CHARS", 60)
    rows = [
        "| General Manager | gm@bdren.net.bd |",
        "| Service Desk | support@bdren.net.bd |",
        "| Head of HR | hr@bdren.net.bd |",
        "| Accounts | accounts@bdren.net.bd |",
        "| Chief Executive Officer | ceo@bdren.net.bd |",
    ]
    table = [chunk(i, f"| Role | Email |\n{row}", "Team BdREN", kind="table") for i, row in enumerate(rows)]
    await index_policy(pool, "bdren", "team", table, doc_type="directory")
    results = await kb.search(pool, EMBEDDER, "bdren", "General Manager HR Chief Executive Officer email")
    found = {r["chunk_index"] for r in results}
    assert {0, 2, 4} <= found
    texts = [r["text"] for r in results]
    assert len(texts) == len(set(texts))


async def fresh_database(pg_dsn):
    """A new, empty database in the test container, as on a first production boot."""
    name = "kb_" + uuid.uuid4().hex[:12]
    admin = await asyncpg.connect(pg_dsn)
    await admin.execute(f"CREATE DATABASE {name}")
    await admin.close()
    return pg_dsn.rsplit("/", 1)[0] + "/" + name


async def test_the_index_lives_in_its_own_schema_apart_from_file_search(pool):
    await index(pool, "bdren", "doc-1", 1, DIRECTORY)
    tables = await pool.fetch(
        "SELECT table_schema, table_name FROM information_schema.tables "
        "WHERE table_name LIKE '%chunks%' ORDER BY 2"
    )
    assert {row["table_schema"] for row in tables} == {"kb"}
    assert await pool.fetchval("SELECT to_regclass('public.kb_chunks')") is None


async def test_concurrent_startups_on_an_empty_database_all_succeed(pg_dsn):
    dsn = await fresh_database(pg_dsn)
    conns = [await asyncpg.connect(dsn) for _ in range(4)]
    try:
        await asyncio.gather(*(kb.ensure_schema(conn) for conn in conns))
        assert await conns[0].fetchval("SELECT to_regclass('kb.chunks')::text") == "kb.chunks"
    finally:
        await asyncio.gather(*(conn.close() for conn in conns))


async def test_concurrent_first_uploads_of_one_institution_create_one_partition(pg_dsn):
    dsn = await fresh_database(pg_dsn)
    pool = await asyncpg.create_pool(dsn, min_size=4, max_size=4)
    try:
        async with pool.acquire() as conn:
            await kb.ensure_schema(conn)
        await asyncio.gather(
            *(
                kb.upsert_chunks(pool, EMBEDDER, "new-uni", f"doc-{n}", 1, "T", "policy", DIRECTORY)
                for n in range(4)
            )
        )
        partitions = await pool.fetch(
            "SELECT c.relname FROM pg_inherits i JOIN pg_class c ON c.oid = i.inhrelid "
            "WHERE i.inhparent = 'kb.chunks'::regclass"
        )
        assert [row["relname"] for row in partitions] == [kb.partition_name("new-uni")]
        assert await pool.fetchval("SELECT count(*) FROM kb.chunks") == 4 * len(DIRECTORY)
    finally:
        await pool.close()


LEGACY_SQL = kb.SCHEMA_SQL.replace("CREATE SCHEMA IF NOT EXISTS kb;", "").replace(
    "kb.chunks", "kb_chunks"
)


async def test_an_index_built_before_the_schema_moves_with_its_rows(pg_dsn):
    dsn = await fresh_database(pg_dsn)
    conn = await asyncpg.connect(dsn)
    try:
        await conn.execute(LEGACY_SQL)
        old = "kb_chunks_" + kb.partition_name("bdren")[len("chunks_") :]
        await conn.execute(f"CREATE TABLE {old} PARTITION OF kb_chunks FOR VALUES IN ('bdren')")
        vector = "[" + ",".join(["0.1"] * kb.KB_DIMENSIONS) + "]"
        await conn.execute(
            "INSERT INTO kb_chunks (tenant_id, doc_id, version, chunk_index, kind, title, doc_type,"
            " text, search_text, embedding, tsv, is_current) VALUES ('bdren', 'doc-1', 1, 0,"
            " 'text', 'Leave policy', 'policy', 'Annual leave is twenty days',"
            " 'annual leave is twenty days', $1::halfvec, to_tsvector('simple', 'leave'), true)",
            vector,
        )

        await kb.ensure_schema(conn)
        await kb.ensure_schema(conn)

        assert await conn.fetchval("SELECT to_regclass('public.kb_chunks')") is None
        assert await conn.fetchval("SELECT count(*) FROM kb.chunks WHERE tenant_id = 'bdren'") == 1
        part = await conn.fetchval("SELECT tableoid::regclass::text FROM kb.chunks")
        assert part == f"kb.{kb.partition_name('bdren')}"
        indexes = await conn.fetch(
            "SELECT indexname FROM pg_indexes WHERE schemaname = 'kb' AND tablename = 'chunks'"
        )
        assert sorted(row["indexname"] for row in indexes) == [
            "kb_chunks_embedding_hnsw",
            "kb_chunks_pkey",
            "kb_chunks_trgm",
            "kb_chunks_tsv",
        ]
    finally:
        await conn.close()
