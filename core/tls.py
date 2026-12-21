"""Проверка HTTPS для биржевых запросов.

Штатный режим проверяет сертификат. Набор доверия собирается из certifi и
официальных сертификатов НУЦ Минцифры, если они лежат в data/certs.
Проверку можно дополнить файлом из INVESTOR_CA_BUNDLE. Отключать проверку
в рабочем режиме нельзя.
"""
from __future__ import annotations

import os
import ssl
from pathlib import Path

import certifi
import requests
from requests.adapters import HTTPAdapter

ROOT = Path(__file__).resolve().parents[1]
CERT_DIR = ROOT / "data" / "certs"
PINNED = {
    "russian_trusted_root_ca.crt": "D26D2D0231B7C39F92CC738512BA54103519E4405D68B5BD703E9788CA8ECF31",
    "russian_trusted_sub_ca.crt": "BBBDE2103E790B999EC62BD03CF625A5A2E7C316E10AFE6A490EEDEAD8B3FD9B",
    "russian_trusted_sub_ca_2024.crt": "2155785036C900DBB5F1BB2A1569C80C55595BD6BF94867A29BBDDBC7D88A3F2",
}


class TlsError(RuntimeError):
    """Понятная ошибка защищённого соединения."""


def _fingerprint(path: Path) -> str:
    from cryptography import x509
    from cryptography.hazmat.backends import default_backend
    from cryptography.hazmat.primitives import hashes

    cert = x509.load_pem_x509_certificate(path.read_bytes(), default_backend())
    return cert.fingerprint(hashes.SHA256()).hex().upper()


def ca_bundle_path() -> Path:
    override = os.getenv("INVESTOR_CA_BUNDLE", "").strip()
    if override:
        path = Path(override)
        if not path.is_file():
            raise TlsError("Файл сертификатов INVESTOR_CA_BUNDLE не найден. Локальная история остаётся доступной.")
        return path
    bundle = CERT_DIR / "investor_ca_bundle.pem"
    parts = [Path(certifi.where()).read_text(encoding="ascii")]
    for name, expected in PINNED.items():
        path = CERT_DIR / name
        if not path.is_file():
            continue
        digest = _fingerprint(path)
        if digest != expected:
            raise TlsError(
                f"Отпечаток сертификата {name} не совпал с опубликованным значением. "
                "Скачайте файл с gosuslugi.ru/crt и повторите попытку."
            )
        parts.append(path.read_text(encoding="ascii"))
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    bundle.write_text("\n".join(parts), encoding="ascii")
    return bundle


class VerifiedAdapter(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        kwargs["ssl_context"] = ssl.create_default_context(cafile=str(ca_bundle_path()))
        return super().init_poolmanager(*args, **kwargs)


def verified_session(user_agent: str) -> requests.Session:
    session = requests.Session()
    session.verify = str(ca_bundle_path())
    session.headers["User-Agent"] = user_agent
    session.mount("https://", VerifiedAdapter())
    return session


def explain_tls(exc: BaseException) -> str:
    text = str(exc)
    if "CERTIFICATE_VERIFY_FAILED" in text or isinstance(exc, ssl.SSLError):
        return (
            "Не удалось проверить сертификат биржевого сервера. "
            "Локальная история доступна без сети. Для загрузки нужен набор сертификатов "
            "data/certs или файл INVESTOR_CA_BUNDLE."
        )
    return "Биржевой сервер сейчас недоступен. Можно продолжить работу с локальной историей."
