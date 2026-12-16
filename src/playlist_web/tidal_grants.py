"""Windows-user-protected refresh grants for MixArc's TIDAL browser sessions."""

from __future__ import annotations

import ctypes
import sqlite3
from contextlib import closing
from ctypes import wintypes
from hashlib import sha256
from pathlib import Path

from pydantic import BaseModel, Field


class RememberedGrant(BaseModel):
    refresh_token: str = Field(min_length=1, repr=False)
    account: str = Field(pattern=r"^[a-z0-9]{64}$")
    expires_at: float = Field(gt=0, allow_inf_nan=False)


class _DataBlob(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("data", ctypes.c_void_p)]


def _dpapi(data: bytes, entropy: bytes, *, protect: bool) -> bytes:
    crypt = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    operation = crypt.CryptProtectData if protect else crypt.CryptUnprotectData
    operation.argtypes = [
        ctypes.POINTER(_DataBlob), ctypes.c_void_p, ctypes.POINTER(_DataBlob),
        ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(_DataBlob),
    ]
    operation.restype = wintypes.BOOL
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p

    data_buffer = ctypes.create_string_buffer(data)
    entropy_buffer = ctypes.create_string_buffer(entropy)
    source = _DataBlob(len(data), ctypes.addressof(data_buffer))
    binding = _DataBlob(len(entropy), ctypes.addressof(entropy_buffer))
    output = _DataBlob()
    # CRYPTPROTECT_UI_FORBIDDEN with user scope, so the server never prompts.
    try:
        if not operation(ctypes.byref(source), None, ctypes.byref(binding), None, None, 0x01, ctypes.byref(output)):
            raise ctypes.WinError(ctypes.get_last_error())
        return ctypes.string_at(output.data, output.size)
    finally:
        ctypes.memset(data_buffer, 0, len(data_buffer))
        if output.data:
            if not protect:
                ctypes.memset(output.data, 0, output.size)
            kernel.LocalFree(output.data)


class WindowsTidalGrants:
    def __init__(self, path: Path, client_id: str) -> None:
        self.path = path
        self.client_id = client_id

    def _key(self, owner: str) -> bytes:
        return sha256(f"MixArc TIDAL grant:{self.client_id}:{owner}".encode()).digest()

    def load(self, owner: str, now: float) -> RememberedGrant | None:
        if not self.path.is_file():
            return None
        key = self._key(owner)
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            row = db.execute(
                "SELECT protected FROM grants WHERE owner = ? AND expires_at > ?", (key.hex(), now),
            ).fetchone()
        if row is None:
            return None
        grant = RememberedGrant.model_validate_json(_dpapi(row[0], key, protect=False))
        return grant if grant.expires_at > now else None

    def save(self, owner: str, grant: RememberedGrant, now: float) -> None:
        key = self._key(owner)
        protected = _dpapi(grant.model_dump_json().encode(), key, protect=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS grants (
                owner TEXT PRIMARY KEY, expires_at REAL NOT NULL, protected BLOB NOT NULL
            )""")
            db.execute("DELETE FROM grants WHERE expires_at <= ?", (now,))
            db.execute("INSERT OR REPLACE INTO grants VALUES (?, ?, ?)", (key.hex(), grant.expires_at, protected))

    def forget(self, owner: str) -> None:
        if self.path.is_file():
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("DELETE FROM grants WHERE owner = ?", (self._key(owner).hex(),))
