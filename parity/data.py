"""Download and parse the multilingual Bible corpus (pinned commit, CC0)."""
from __future__ import annotations

import json
import re
import threading
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SOURCE_COMMIT = "44e5fca1bfb369a5da2ee23ebc6f421c88489c5c"
RAW = f"https://raw.githubusercontent.com/christos-c/bible-corpus/{SOURCE_COMMIT}/bibles"
CACHE = Path(__file__).resolve().parent.parent / "data" / "cache"
TEST_BOOKS = ("b.MAR", "b.ROM")
MIN_TEST = 500


def file_names() -> list[str]:
    """XML file names at the pinned commit (listed in bible_files.json), minus pre-tokenised duplicates."""
    names = json.loads((Path(__file__).with_name("bible_files.json")).read_text())
    return [n for n in names if "-tok" not in n.lower()]


def verses(name: str) -> dict[str, str]:
    """Verse id (e.g. 'b.MAR.1.1') -> text."""
    path = CACHE / "verses" / (name[:-4] + ".json")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{RAW}/{urllib.request.quote(name)}", timeout=120) as r:
            root = ET.fromstring(r.read())
        out = {}
        for seg in root.iter("seg"):
            vid, text = seg.get("id"), (seg.text or "").strip()
            if vid and text:
                out[vid] = " ".join(text.split())
        path.write_text(json.dumps(out, ensure_ascii=False))
    return json.loads(path.read_text())


def book(vid: str) -> str:
    return ".".join(vid.split(".")[:2])


def load_all(threads: int = 8):
    """Return {language: (train_texts, test_ids)}, English verses, and the kept language list."""
    names = file_names()
    with ThreadPoolExecutor(threads) as ex:
        all_v = dict(zip(names, ex.map(verses, names)))
    eng = all_v["English.xml"]
    langs = {}
    for name, v in all_v.items():
        test = sorted(i for i in v if book(i) in TEST_BOOKS and i in eng)
        if len(test) < MIN_TEST:
            continue
        train = [t for i, t in v.items() if book(i) not in TEST_BOOKS]
        langs[name[:-4]] = {"train": train, "test_ids": test, "verses": v}
    return langs, eng


_ISO_LOCK = threading.Lock()


def iso(name: str) -> str | None:
    """ISO 639-3 code from the XML header of a Bible file (cached; thread-safe)."""
    path = CACHE / "iso.json"
    with _ISO_LOCK:
        known = json.loads(path.read_text()) if path.exists() else {}
        if name in known:
            return known[name]
    if True:
        req = urllib.request.Request(f"{RAW}/{urllib.request.quote(name)}", headers={"Range": "bytes=0-4095"})
        with urllib.request.urlopen(req, timeout=60) as r:
            head = r.read().decode("utf-8", "ignore")
        m = re.search(r"iso639=['\"]([a-z]{3})", head)
        code = m.group(1) if m else None
    with _ISO_LOCK:
        known = json.loads(path.read_text()) if path.exists() else {}
        known[name] = code
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(known, indent=0, sort_keys=True))
    return code


# Out-of-domain check (exploratory): the Universal Declaration of Human Rights, from nltk_data's udhr2
UDHR_COMMIT = "550b6625bcef1f2abff2ff770a5a0d272c9c6b2a"
UDHR_ZIP = f"https://raw.githubusercontent.com/nltk/nltk_data/{UDHR_COMMIT}/packages/corpora/udhr2.zip"


def udhr() -> dict[str, str]:
    """ISO code (file stem) -> full UDHR text."""
    import io
    import zipfile
    path = CACHE / "udhr2.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(UDHR_ZIP, timeout=120) as r:
            path.write_bytes(r.read())
    out = {}
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if n.endswith(".txt"):
                out[n.split("/")[-1][:-4]] = " ".join(z.read(n).decode("utf-8", "ignore").split())
    return out
