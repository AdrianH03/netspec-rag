import time
from pathlib import Path
import httpx
from src.config import RFC_SOURCES, settings

HEADERS = {
    "User-Agent": "NetSpec-RAG-Academic-Project/1.0 (BME-VIK; educational research)"
}

def download_all_rfcs(force: bool = False) -> list[Path]:
    settings.ensure_directories()
    raw_dir = Path(settings.raw_rfc_dir)
    downloaded_paths: list[Path] = []

    with httpx.Client(headers=HEADERS, timeout=30.0, follow_redirects=True) as client:
        for source in RFC_SOURCES:
            dest = raw_dir / source["filename"]
            if dest.exists() and dest.stat().st_size > 10_000 and not force:
                print(f"[SKIP] {source['rfc_number']} ({source['protocol']}) már létezik: {dest}")
                downloaded_paths.append(dest)
                continue

            print(f"[GET]  {source['rfc_number']} ({source['protocol']}) <- {source['url']}")
            resp = client.get(source["url"])
            resp.raise_for_status()
            dest.write_text(resp.text, encoding="utf-8")
            downloaded_paths.append(dest)
            time.sleep(0.3)

    create_sample_rfc()
    return downloaded_paths


def create_sample_rfc() -> Path:
    settings.ensure_directories()
    raw_ipv6 = Path(settings.raw_rfc_dir) / "rfc8200.txt"
    sample_path = Path(settings.sample_rfc_dir) / "rfc8200_sample.txt"

    if not raw_ipv6.exists():
        return sample_path

    full_text = raw_ipv6.read_text(encoding="utf-8", errors="replace")
    # Az első ~25 000 karakter tartalmazza az IPv6 fejlécet és a kiterjesztési fejlécek sorrendjét
    cutoff = full_text.find("\n5.  Packet Size Issues")
    excerpt = full_text[:cutoff] if cutoff != -1 else full_text[:25_000]
    sample_path.write_text(excerpt, encoding="utf-8")
    print(f"[SAMPLE] Mintafájl elkészült ({len(excerpt)} bájt): {sample_path}")
    return sample_path

if __name__ == "__main__":
    download_all_rfcs()