"""Exercise owned outputs, including the successful urllib3 DEBUG leak path."""
import io
import logging

import pytest

from src.logging_utils import CredentialRedactingFormatter, playlist_log_file


@pytest.mark.parametrize("message, secrets", [
    ('GET /?method=user.getrecenttracks&api_key=fake-key-123&page=2 HTTP/1.1', ["fake-key-123"]),
    ('GET /?api_key=fake-key-123&token=fake-token-456&format=json', ["fake-key-123", "fake-token-456"]),
    ('Authorization: Bearer fake-bearer-789', ["fake-bearer-789"]),
    ('Authorization: Basic fake-basic-789', ["fake-basic-789"]),
    ("{'api_key': 'fake-key-123', 'password': 'fake-password'}", ["fake-key-123", "fake-password"]),
    ('--api-key fake-key-123 --token fake-token-456', ["fake-key-123", "fake-token-456"]),
    ('password="fake password; with punctuation" page=3', ["fake", "punctuation"]),
    ("--api-key 'fake key with spaces' --page 3", ["fake", "spaces"]),
])
def test_formatter_redacts_interpolated_arguments_without_mutating_record(message, secrets):
    record = logging.LogRecord("test", logging.DEBUG, __file__, 1, "%s", (message,), None)
    formatter = CredentialRedactingFormatter("%(message)s")
    rendered = formatter.format(record)
    for secret in secrets:
        assert secret not in rendered
    assert record.args == (message,)
    assert formatter.format(record) == rendered
    if "page=2" in message:
        assert "page=2" in rendered
    if "format=json" in message:
        assert "format=json" in rendered


def test_worker_and_playlist_handlers_close_http_debug_path_and_redact_exceptions(tmp_path, monkeypatch):
    from src.playlist_gui import worker

    root = logging.getLogger()
    handlers, root_level = root.handlers[:], root.level
    names = ("urllib3", "urllib3.connectionpool", "requests", "musicbrainzngs", "httpx", "httpcore")
    previous_levels = {name: logging.getLogger(name).level for name in names}
    events = []
    monkeypatch.setattr(worker, "emit_log", lambda level, msg: events.append((level, msg)))
    try:
        worker.setup_worker_logging()
        http = logging.getLogger("urllib3.connectionpool")
        with playlist_log_file("Steinbrink", "request-log-safety", dir=tmp_path) as path:
            http.debug('GET /?api_key=%s&page=2', "synthetic-debug-key")
            # Even if a future dependency explicitly re-enables its logger,
            # the file formatter must protect it independently of suppression.
            http.setLevel(logging.DEBUG)
            http.debug('forced GET /?api_key=%s&page=3', "synthetic-forced-key")
            try:
                raise RuntimeError('failure https://example.test/?api_key=synthetic-error-key&page=4')
            except RuntimeError:
                http.warning("HTTP failure", exc_info=True)
        output = path.read_text(encoding="utf-8")
        assert "synthetic-debug-key" not in output
        assert "synthetic-forced-key" not in output
        assert "synthetic-error-key" not in output
        assert "page=2" not in output
        assert "page=3" in output and "page=4" in output
        assert "HTTP failure" in output and "RuntimeError" in output
        assert events and all("synthetic-error-key" not in msg for _, msg in events)
    finally:
        root.handlers[:] = handlers
        root.setLevel(root_level)
        for name, level in previous_levels.items():
            logging.getLogger(name).setLevel(level)


def test_plain_diagnostic_paths_are_preserved():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(CredentialRedactingFormatter("%(message)s"))
    path = r"C:\Users\Listener\Music\artifact.npz"
    handler.handle(logging.LogRecord("test", logging.INFO, __file__, 1, "artifact=%s", (path,), None))
    assert path in stream.getvalue()
