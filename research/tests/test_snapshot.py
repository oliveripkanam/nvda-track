import hashlib
import json

from nvtrack import snapshot


def test_digests_cover_every_file(tmp_path):
    (tmp_path / "u1").mkdir()
    (tmp_path / "u1" / "a.parquet").write_bytes(b"abc")
    (tmp_path / "b.txt").write_bytes(b"")
    found = snapshot.digests(tmp_path)
    assert list(found) == ["b.txt", "u1/a.parquet"]
    assert found["u1/a.parquet"] == {"sha256": hashlib.sha256(b"abc").hexdigest(), "bytes": 3}


def test_check_reports_any_change(tmp_path, capsys):
    data = tmp_path / "data"
    data.mkdir()
    (data / "a").write_bytes(b"one")
    (data / "b").write_bytes(b"two")
    record = tmp_path / "snapshot.json"
    assert snapshot.main(["--data-dir", str(data), "--key", "k1", "--out", str(record)]) == 0
    assert json.loads(record.read_text(encoding="utf-8"))["cache_key"] == "k1"
    assert snapshot.main(["--data-dir", str(data), "--check", str(record)]) == 0
    (data / "a").write_bytes(b"ONE")
    (data / "b").unlink()
    (data / "c").write_bytes(b"three")
    assert snapshot.main(["--data-dir", str(data), "--check", str(record)]) == 1
    err = capsys.readouterr().err
    assert "changed: a" in err and "missing: b" in err and "added: c" in err
