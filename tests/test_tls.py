from pathlib import Path

from core.tls import PINNED, ca_bundle_path


def test_official_ca_fingerprints_are_pinned():
    assert PINNED["russian_trusted_root_ca.crt"].startswith("D26D2D02")
    bundle = ca_bundle_path()
    text = Path(bundle).read_text(encoding="ascii")
    assert "BEGIN CERTIFICATE" in text
    assert "verify = False" not in Path("data/load_markets.py").read_text(encoding="utf-8")
    assert "verify=False" not in Path("data/load_markets.py").read_text(encoding="utf-8")
