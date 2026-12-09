"""
db.py - one Neo4j driver for the app; every query runs in a READ session with parameters.

Connection details come from the environment / .env (see config.py):
NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, NEO4J_DATABASE (optional).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from f1rag.config import env


class GraphUnavailable(RuntimeError):
    pass


def make_driver(uri: str, auth):
    """Encrypted, fully verified connection that trusts the `certifi` CA bundle.
    Why: on some Windows machines the root CA of Aura's certificate (SSL.com) is not yet in the
    Windows store, and Python cannot trigger Windows' on-demand root download, so `neo4j+s://`
    fails with 'self-signed certificate in certificate chain'. `neo4j+s://x` is rewritten to the
    equivalent `neo4j://x` + encrypted=True + certifi roots (verification stays ON)."""
    from neo4j import GraphDatabase, TrustCustomCAs
    for secure, plain in (("neo4j+s://", "neo4j://"), ("bolt+s://", "bolt://")):
        if uri.startswith(secure):
            import certifi
            return GraphDatabase.driver(plain + uri[len(secure):], auth=auth, encrypted=True,
                                        trusted_certificates=TrustCustomCAs(certifi.where()))
    return GraphDatabase.driver(uri, auth=auth)


@lru_cache(maxsize=1)
def _driver():
    uri, user, pwd = env("NEO4J_URI"), env("NEO4J_USERNAME"), env("NEO4J_PASSWORD")
    if not (uri and user and pwd):
        raise GraphUnavailable("NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD are not set (.env).")
    drv = make_driver(uri, (user, pwd))
    drv.verify_connectivity()
    return drv


def _plain(value: Any) -> Any:
    """Neo4j temporal / node values -> JSON-friendly Python values."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "iso_format"):          # neo4j.time.Date / DateTime
        return value.iso_format()
    if isinstance(value, float):
        return round(value, 3)
    return value


def _read(tx, cypher, params):
    result = tx.run(cypher, params)
    rows = [{k: _plain(v) for k, v in rec.items()} for rec in result]
    return list(result.keys()), rows


def run(cypher: str, params: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    """Execute a parameterised template in a managed READ transaction. Returns (columns, rows).
    A free Aura instance sometimes drops idle connections ("defunct connection"): execute_read
    retries transient errors itself, and if the pooled driver is dead we rebuild it once."""
    from neo4j import READ_ACCESS
    from neo4j.exceptions import ServiceUnavailable, SessionExpired
    for attempt in range(2):
        try:
            drv = _driver()
        except GraphUnavailable:
            raise
        except Exception as e:                    # unreachable / auth failure
            _driver.cache_clear()
            raise GraphUnavailable(f"Cannot reach the knowledge graph: {type(e).__name__}") from e
        try:
            with drv.session(database=env("NEO4J_DATABASE"), default_access_mode=READ_ACCESS) as s:
                return s.execute_read(_read, cypher, params)
        except (SessionExpired, ServiceUnavailable) as e:
            try:
                drv.close()
            except Exception:
                pass
            _driver.cache_clear()
            if attempt == 1:
                raise GraphUnavailable(f"Cannot reach the knowledge graph: {type(e).__name__}") from e


def ping() -> bool:
    try:
        run("RETURN 1 AS ok", {})
        return True
    except Exception:
        return False
