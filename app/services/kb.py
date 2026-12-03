# app/services/kb.py
"""Institution knowledge base index: one table partitioned by tenant, searched hybrid.

Everything lives in its own Postgres schema, ``kb``, apart from file search's tables in
``public``: names cannot clash, and the index can be dumped or dropped on its own
(``pg_dump -n kb``, ``DROP SCHEMA kb CASCADE``). The ``vector`` and ``pg_trgm`` extensions stay
in ``public``, where file search already has ``vector``.

Synapse's ingestion worker parses and chunks documents; this module only embeds the chunks
it is given, stores them per tenant, flips which version is searchable, and answers queries.
The tenant always comes from the caller's signed claim (see ``app/routes/kb_routes.py``).
"""

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from typing import List, Optional, Protocol, Sequence

KB_DIMENSIONS = 1536
RRF_K = 60
CANDIDATES = 40
EF_SEARCH = 80
SECTION_CHARS = 4000
SECTION_REACH = 8
SECTION_JOINER = "\n\n"

_JOINERS = re.compile("[‌‍]")
_BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


class Embedder(Protocol):
    async def aembed_documents(self, texts: List[str]) -> List[List[float]]: ...

    async def aembed_query(self, text: str) -> List[float]: ...


@dataclass(frozen=True)
class ChunkIn:
    chunk_index: int
    kind: str
    section_path: str
    page_start: Optional[int]
    page_end: Optional[int]
    text: str
    embed_text: str


def fold(text: str) -> str:
    """Search-side folding, applied identically to indexed text and to queries."""
    text = unicodedata.normalize("NFC", text)
    text = _JOINERS.sub("", text).translate(_BANGLA_DIGITS)
    return text.lower()


SCHEMA = "kb"
TABLE = f"{SCHEMA}.chunks"
_LEGACY_TABLE = "public.kb_chunks"
_LEGACY_PREFIX = "kb_chunks_"
# One advisory lock key for all knowledge base DDL: the schema at startup and each new
# tenant partition. Two workers (or two processes) creating the same object at once would
# otherwise fail with a duplicate-name error.
_DDL_LOCK = "SELECT pg_advisory_xact_lock(hashtext('kb_ddl'))"


def partition_name(tenant_id: str) -> str:
    """The tenant's partition, unqualified; it lives in ``SCHEMA``."""
    return "chunks_" + hashlib.sha1(tenant_id.encode("utf-8")).hexdigest()[:16]


def _vector(values: Sequence[float]) -> str:
    if len(values) != KB_DIMENSIONS:
        raise ValueError(
            f"Embedding has {len(values)} dimensions, expected {KB_DIMENSIONS}; "
            "check EMBEDDINGS_DIMENSIONS=1536 and that the embeddings model supports it"
        )
    return "[" + ",".join(repr(float(v)) for v in values) + "]"


SCHEMA_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE SCHEMA IF NOT EXISTS {SCHEMA};
CREATE TABLE IF NOT EXISTS {TABLE} (
    tenant_id    text        NOT NULL,
    doc_id       text        NOT NULL,
    version      integer     NOT NULL,
    chunk_index  integer     NOT NULL,
    kind         text        NOT NULL,
    title        text        NOT NULL,
    doc_type     text        NOT NULL,
    section_path text        NOT NULL DEFAULT '',
    page_start   integer,
    page_end     integer,
    text         text        NOT NULL,
    search_text  text        NOT NULL,
    embedding    halfvec({KB_DIMENSIONS}) NOT NULL,
    tsv          tsvector    NOT NULL,
    is_current   boolean     NOT NULL DEFAULT false,
    created_at   timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, doc_id, version, chunk_index)
) PARTITION BY LIST (tenant_id);
CREATE INDEX IF NOT EXISTS kb_chunks_embedding_hnsw ON {TABLE}
    USING hnsw (embedding halfvec_cosine_ops) WITH (m = 16, ef_construction = 64)
    WHERE is_current;
CREATE INDEX IF NOT EXISTS kb_chunks_tsv ON {TABLE} USING gin (tsv) WHERE is_current;
CREATE INDEX IF NOT EXISTS kb_chunks_trgm ON {TABLE}
    USING gin (search_text gin_trgm_ops) WHERE is_current;
"""


async def _move_legacy_table(conn) -> None:
    """Moves an index built before the ``kb`` schema (``public.kb_chunks`` and its
    ``public.kb_chunks_<hash>`` partitions) into ``kb``, keeping its rows and indexes. Index
    names move with their tables, which is why ``SCHEMA_SQL`` keeps the ``kb_chunks_`` names."""
    moving = await conn.fetchval(
        "SELECT to_regclass($1) IS NOT NULL AND to_regclass($2) IS NULL", _LEGACY_TABLE, TABLE
    )
    if not moving:
        return
    await conn.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
    partitions = await conn.fetch(
        "SELECT c.relname FROM pg_inherits i JOIN pg_class c ON c.oid = i.inhrelid "
        "WHERE i.inhparent = $1::regclass",
        _LEGACY_TABLE,
    )
    for row in partitions:
        old = row["relname"]
        await conn.execute(f'ALTER TABLE public."{old}" SET SCHEMA {SCHEMA}')
        if old.startswith(_LEGACY_PREFIX):
            new = "chunks_" + old[len(_LEGACY_PREFIX) :]
            await conn.execute(f'ALTER TABLE {SCHEMA}."{old}" RENAME TO "{new}"')
    await conn.execute(f"ALTER TABLE {_LEGACY_TABLE} SET SCHEMA {SCHEMA}")
    await conn.execute(f"ALTER TABLE {SCHEMA}.kb_chunks RENAME TO chunks")


async def ensure_schema(conn) -> None:
    """Creates (or moves) the index. Safe to run from several processes at once."""
    async with conn.transaction():
        await conn.execute(_DDL_LOCK)
        await _move_legacy_table(conn)
        await conn.execute(SCHEMA_SQL)


async def ensure_partition(conn, tenant_id: str) -> None:
    """Creates the tenant's partition on its first upload. Indexes declared on the parent are
    created on it by Postgres. The lock is only taken when the partition is missing."""
    name = partition_name(tenant_id)
    if await conn.fetchval("SELECT to_regclass($1) IS NOT NULL", f"{SCHEMA}.{name}"):
        return
    literal = tenant_id.replace("'", "''")
    async with conn.transaction():
        await conn.execute(_DDL_LOCK)
        await conn.execute(
            f"CREATE TABLE IF NOT EXISTS {SCHEMA}.{name} PARTITION OF {TABLE} "
            f"FOR VALUES IN ('{literal}')"
        )


async def upsert_chunks(
    pool,
    embedder: Embedder,
    tenant_id: str,
    doc_id: str,
    version: int,
    title: str,
    doc_type: str,
    chunks: List[ChunkIn],
) -> int:
    if not chunks:
        return 0
    vectors = await embedder.aembed_documents([c.embed_text for c in chunks])
    rows = [
        (
            tenant_id,
            doc_id,
            version,
            c.chunk_index,
            c.kind,
            title,
            doc_type,
            c.section_path,
            c.page_start,
            c.page_end,
            c.text,
            fold(c.text),
            _vector(vector),
            fold(f"{title} {c.section_path}"),
        )
        for c, vector in zip(chunks, vectors)
    ]
    async with pool.acquire() as conn:
        await ensure_partition(conn, tenant_id)
        await conn.executemany(
            """
            INSERT INTO kb.chunks (tenant_id, doc_id, version, chunk_index, kind, title,
                doc_type, section_path, page_start, page_end, text, search_text, embedding, tsv)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13::halfvec,
                setweight(to_tsvector('simple', $14), 'A')
                    || setweight(to_tsvector('simple', $12), 'D'))
            ON CONFLICT (tenant_id, doc_id, version, chunk_index) DO UPDATE SET
                kind = EXCLUDED.kind, title = EXCLUDED.title, doc_type = EXCLUDED.doc_type,
                section_path = EXCLUDED.section_path, page_start = EXCLUDED.page_start,
                page_end = EXCLUDED.page_end, text = EXCLUDED.text,
                search_text = EXCLUDED.search_text, embedding = EXCLUDED.embedding,
                tsv = EXCLUDED.tsv
            """,
            rows,
        )
    return len(rows)


async def activate(pool, tenant_id: str, doc_id: str, version: int) -> int:
    """Makes ``version`` the searchable one and drops every other version, atomically."""
    async with pool.acquire() as conn:
        async with conn.transaction():
            count = await conn.fetchval(
                "SELECT count(*) FROM kb.chunks WHERE tenant_id = $1 AND doc_id = $2 AND version = $3",
                tenant_id,
                doc_id,
                version,
            )
            if not count:
                return 0
            await conn.execute(
                "DELETE FROM kb.chunks WHERE tenant_id = $1 AND doc_id = $2 AND version <> $3",
                tenant_id,
                doc_id,
                version,
            )
            await conn.execute(
                "UPDATE kb.chunks SET is_current = true WHERE tenant_id = $1 AND doc_id = $2",
                tenant_id,
                doc_id,
            )
    return count


async def list_document_ids(pool, tenant_id: str) -> List[str]:
    """Every document this tenant has chunks for, current or not, for reconciliation."""
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT DISTINCT doc_id FROM kb.chunks WHERE tenant_id = $1 ORDER BY doc_id", tenant_id
        )
    return [row["doc_id"] for row in rows]


async def remove_document(pool, tenant_id: str, doc_id: str) -> int:
    async with pool.acquire() as conn:
        result = await conn.execute(
            "DELETE FROM kb.chunks WHERE tenant_id = $1 AND doc_id = $2", tenant_id, doc_id
        )
    return int(result.split()[-1])


async def rename_document(
    pool, tenant_id: str, doc_id: str, title: Optional[str], doc_type: Optional[str]
) -> int:
    """Updates a document's title and type on every stored version and rebuilds the weighted
    keyword index, which carries the title. Embeddings keep the old title until re-indexed."""
    async with pool.acquire() as conn:
        async with conn.transaction():
            rows = await conn.fetch(
                "SELECT version, chunk_index, title, section_path FROM kb.chunks "
                "WHERE tenant_id = $1 AND doc_id = $2",
                tenant_id,
                doc_id,
            )
            updates = [
                (
                    tenant_id,
                    doc_id,
                    row["version"],
                    row["chunk_index"],
                    title or row["title"],
                    doc_type,
                    fold(f"{title or row['title']} {row['section_path']}"),
                )
                for row in rows
            ]
            await conn.executemany(
                """
                UPDATE kb.chunks SET title = $5, doc_type = COALESCE($6, doc_type),
                    tsv = setweight(to_tsvector('simple', $7), 'A')
                        || setweight(to_tsvector('simple', search_text), 'D')
                WHERE tenant_id = $1 AND doc_id = $2 AND version = $3 AND chunk_index = $4
                """,
                updates,
            )
    return len(rows)


SEARCH_SQL = """
WITH vec AS (
    SELECT doc_id, version, chunk_index,
           row_number() OVER (ORDER BY embedding <=> $2::halfvec) AS r
    FROM kb.chunks
    WHERE tenant_id = $1 AND is_current AND ($5::text[] IS NULL OR doc_type = ANY($5))
    ORDER BY embedding <=> $2::halfvec
    LIMIT $4
),
kw AS (
    SELECT doc_id, version, chunk_index,
           row_number() OVER (ORDER BY ts_rank_cd(tsv, q) DESC) AS r
    FROM kb.chunks, websearch_to_tsquery('simple', $3) AS q
    WHERE tenant_id = $1 AND is_current AND tsv @@ q
      AND ($5::text[] IS NULL OR doc_type = ANY($5))
    ORDER BY ts_rank_cd(tsv, q) DESC
    LIMIT $4
),
tri AS (
    SELECT doc_id, version, chunk_index,
           row_number() OVER (ORDER BY word_similarity($3, search_text) DESC) AS r
    FROM kb.chunks
    WHERE tenant_id = $1 AND is_current AND $3 <% search_text
      AND ($5::text[] IS NULL OR doc_type = ANY($5))
    ORDER BY word_similarity($3, search_text) DESC
    LIMIT $4
),
fused AS (
    SELECT doc_id, version, chunk_index, sum(1.0 / ($6 + r)) AS score
    FROM (SELECT * FROM vec UNION ALL SELECT * FROM kw UNION ALL SELECT * FROM tri) ranked
    GROUP BY doc_id, version, chunk_index
)
SELECT c.doc_id, c.version, c.chunk_index, c.kind, c.title, c.doc_type, c.section_path,
       c.page_start, c.page_end, c.text, f.score
FROM fused f
JOIN kb.chunks c ON c.tenant_id = $1 AND c.doc_id = f.doc_id
    AND c.version = f.version AND c.chunk_index = f.chunk_index
ORDER BY f.score DESC
LIMIT $7
"""


SECTION_SQL = """
SELECT c.doc_id, c.version, c.section_path, c.chunk_index, c.page_start, c.page_end, c.text
FROM (
    SELECT DISTINCT s.doc_id, s.version, s.section_path, g AS chunk_index
    FROM unnest($2::text[], $3::integer[], $4::text[], $5::integer[])
        AS s(doc_id, version, section_path, hit),
        generate_series(s.hit - $6, s.hit + $6) AS g
) w
JOIN kb.chunks c ON c.tenant_id = $1 AND c.is_current AND c.doc_id = w.doc_id
    AND c.version = w.version AND c.chunk_index = w.chunk_index
    AND c.section_path = w.section_path
"""


def _section_key(row) -> tuple:
    return (row["doc_id"], row["version"], row["section_path"])


def _run(by_index: dict, hit: int, shown: set) -> List[dict]:
    """The chunks around the hit whose chunk_index runs on without a gap or an already shown
    chunk, so two sections that share a heading text are never joined."""
    lo = hi = hit
    while lo - 1 in by_index and lo - 1 not in shown:
        lo -= 1
    while hi + 1 in by_index and hi + 1 not in shown:
        hi += 1
    return [by_index[i] for i in range(lo, hi + 1)]


def _nearest_window(chunks: List[dict], hit: int) -> List[dict]:
    """Grows outwards from the hit, nearest chunk first, while the joined text fits; a side
    stops at the first chunk that does not fit so the window stays contiguous."""
    lo = hi = hit
    size = len(chunks[hit]["text"])
    for i in sorted(range(len(chunks)), key=lambda i: (abs(i - hit), i)):
        if i not in (lo - 1, hi + 1):
            continue
        grown = size + len(SECTION_JOINER) + len(chunks[i]["text"])
        if grown > SECTION_CHARS:
            continue
        size = grown
        lo, hi = min(lo, i), max(hi, i)
    return chunks[lo : hi + 1]


def _merged(hit: dict, window: List[dict]) -> dict:
    starts = [c["page_start"] for c in window if c["page_start"] is not None]
    ends = [c["page_end"] for c in window if c["page_end"] is not None]
    return {
        **hit,
        "text": SECTION_JOINER.join(c["text"] for c in window),
        "page_start": min(starts) if starts else hit["page_start"],
        "page_end": max(ends) if ends else hit["page_end"],
    }


async def _fetch_sections(conn, tenant_id: str, hits: List[dict]) -> dict:
    titled = [hit for hit in hits if hit["section_path"]]
    if not titled:
        return {}
    rows = await conn.fetch(
        SECTION_SQL,
        tenant_id,
        [hit["doc_id"] for hit in titled],
        [hit["version"] for hit in titled],
        [hit["section_path"] for hit in titled],
        [hit["chunk_index"] for hit in titled],
        SECTION_REACH,
    )
    sections = {}
    for row in rows:
        sections.setdefault(_section_key(row), {})[row["chunk_index"]] = dict(row)
    return sections


async def _expand_sections(conn, tenant_id: str, rows, k: int) -> List[dict]:
    """Walks the ranked hits, replacing each titled hit with the run of its section around it
    (one query for all hits, capped near the hit). A hit whose chunk an earlier result already
    showed is skipped, so no text comes back twice while other parts of a long section or
    other row groups of a table still do."""
    hits = [dict(row) for row in rows]
    sections = await _fetch_sections(conn, tenant_id, hits)
    shown = {}
    results = []
    for hit in hits:
        if len(results) == k:
            break
        key = _section_key(hit)
        chunks = sections.get(key, {}) if hit["section_path"] else {}
        if hit["chunk_index"] not in chunks:
            results.append(hit)
            continue
        done = shown.setdefault(key, set())
        if hit["chunk_index"] in done:
            continue
        run = _run(chunks, hit["chunk_index"], done)
        window = _nearest_window(run, hit["chunk_index"] - run[0]["chunk_index"])
        done.update(c["chunk_index"] for c in window)
        results.append(_merged(hit, window))
    return results


async def search(
    pool,
    embedder: Embedder,
    tenant_id: str,
    query: str,
    k: int = 8,
    doc_types: Optional[List[str]] = None,
) -> List[dict]:
    """Hybrid ranking, then one result per section with the section's other chunks merged in."""
    vector = _vector(await embedder.aembed_query(query))
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute(f"SET LOCAL hnsw.ef_search = {EF_SEARCH}")
            rows = await conn.fetch(
                SEARCH_SQL,
                tenant_id,
                vector,
                fold(query),
                CANDIDATES,
                doc_types or None,
                RRF_K,
                max(k, CANDIDATES),
            )
            return await _expand_sections(conn, tenant_id, rows, k)
