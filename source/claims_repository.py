"""Compatibility imports; implementation lives in Reserving Studio Core."""

from reserving_studio_core.claims_repository import (
    ClaimsRepository as ClaimsRepository,
    DEFAULT_CLAIMS_COLUMN_MAP as DEFAULT_CLAIMS_COLUMN_MAP,
    _build_sql_connection as _build_sql_connection,
)
