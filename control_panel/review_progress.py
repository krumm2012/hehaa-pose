"""Persist review progress locally. Retry only after consent and revalidate every cached round."""
from contextlib import closing
import hashlib
import json
import time

import astra_transport

_SCHEMA = """
CREATE TABLE IF NOT EXISTS astra_jobs (
    session_id TEXT PRIMARY KEY, revision_id TEXT, status TEXT NOT NULL,
    stage TEXT NOT NULL, updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS astra_rounds (
    session_id TEXT NOT NULL REFERENCES astra_jobs(session_id) ON DELETE CASCADE,
    fingerprint TEXT NOT NULL, response TEXT NOT NULL, digest TEXT NOT NULL,
    PRIMARY KEY(session_id,fingerprint)
);
"""


class ReviewProgress:
    def __init__(self, db):
        self.db = db
        with db._lock, closing(db._connect()) as conn, conn:
            conn.executescript(_SCHEMA)

    def recover(self):
        with self.db._lock, closing(self.db._connect()) as conn:
            return {r['session_id']: dict(status='interrupted', stage=r['stage'], revision=r['revision_id'],
                        saved=r['saved'], updated_at=r['updated_at'])
                    for r in conn.execute("""SELECT j.*, (SELECT count(*) FROM astra_rounds r
                        WHERE r.session_id=j.session_id) AS saved FROM astra_jobs j""")}

    def update(self, sid, revision, status, stage):
        with self.db._lock, closing(self.db._connect()) as conn, conn:
            if status == 'completed':
                conn.execute('DELETE FROM astra_jobs WHERE session_id=?', (sid,))
                return 0
            conn.execute('DELETE FROM astra_jobs WHERE session_id=? AND revision_id IS NOT ?', (sid,revision))
            conn.execute("""INSERT INTO astra_jobs VALUES(?,?,?,?,?) ON CONFLICT(session_id)
                DO UPDATE SET status=excluded.status,stage=excluded.stage,updated_at=excluded.updated_at""",
                (sid, revision, status, stage, time.time()))
            return conn.execute('SELECT count(*) FROM astra_rounds WHERE session_id=?', (sid,)).fetchone()[0]


class ResumableTransport:
    """One worker per session. Neither the source images nor the request body enter SQLite."""
    def __init__(self, db, sid):
        self.db = db
        self.sid = sid
        self.key = None

    def __call__(self, instructions, facts, schema, images):
        args = (instructions, facts, schema, images)
        self.key = hashlib.sha256(astra_transport.request_body(*args)).hexdigest()
        with self.db._lock, closing(self.db._connect()) as conn:
            row = conn.execute('SELECT response,digest FROM astra_rounds WHERE session_id=? AND fingerprint=?',
                               (self.sid, self.key)).fetchone()
        if row and hashlib.sha256(row['response'].encode()).hexdigest() == row['digest']:
            value, meta = json.loads(row['response'])
            if meta.get('request_sha256') == self.key:
                return value, dict(meta, resumed=True)
        return astra_transport.responses(*args)

    def record_validated(self, value, meta):
        if meta.get('resumed'):
            return
        if meta.get('request_sha256') != self.key:
            raise ValueError('请求摘要不一致，已停止复核')
        response = json.dumps([value,meta], ensure_ascii=False, allow_nan=False)
        with self.db._lock, closing(self.db._connect()) as conn, conn:
            conn.execute('INSERT OR REPLACE INTO astra_rounds VALUES(?,?,?,?)',
                         (self.sid, self.key, response, hashlib.sha256(response.encode()).hexdigest()))
