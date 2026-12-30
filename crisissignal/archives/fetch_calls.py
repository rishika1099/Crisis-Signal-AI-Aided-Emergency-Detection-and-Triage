"""Fetch historical public records for offline linkage. Never download victim attributes."""

import json, re, hashlib, sys
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode

DATA = Path(__file__).resolve().parents[2] / "data" / "requests"
CODES = [a + b for a in ("10S", "24S", "34S") for b in ("1", "2", "9")] + ["10S4"]


def fetch(year, kind):
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"{kind}{year}.json"
    if path.exists():
        return
    if kind == "calls":
        source = "d6zx-ckhd"
        fields = "cad_evnt_id,add_ts,radio_code,latitude,longitude"
        where = f"create_date >= '{year}-01-01' AND create_date < '{year+1}-01-01' AND radio_code IN {tuple(CODES)}"
    else:
        source = "833y-fsy8"
        fields = "incident_key,occur_date,occur_time,latitude,longitude"
        where = f"occur_date >= '{year}-01-01' AND occur_date < '{year+1}-01-01'"
    params = {"$select": fields, "$where": where, "$limit": 100000}
    url = f"https://data.cityofnewyork.us/resource/{source}.json?" + urlencode(params)
    buf = subprocess.check_output(["curl", "-fsSL", "--max-time", "160", url])
    rows = json.loads(buf)
    assert 0 < len(rows) < 100000
    path.write_bytes(buf)
    print(year, kind, len(rows), flush=True)


# A fixed sample of historical log dates located by searching for firearm terms.
LOG_DATES = """20180511 20190206 20191004 20200125 20201118 20210111 20210719 20210920 20211001 20211003 20211029 20211116 20211129 20220202 20220819 20221119 20240210 20240305 20240315 20240329 20240401 20240607 20240720 20240827 20240914 20241013 20241018 20241121 20241122 20241204 20250427 20250924 20251111 20260118""".split()
CAD = DATA.parent / "cad"


LOG_HASH = "2ceffa3ad0c4bf727a867573fae7975c54cf6f8831f6044cbef875772ea1490c"
CITY_URL = "https://www.minneapolismn.gov/media/-www-content-assets/documents/archive/police/critical-incidents/24-160156_911-Transcripts_Privacy-Policy_Redacted.pdf"


def fetch_logs():
    CAD.mkdir(exist_ok=True)
    sources = {
        day: f"https://alternate.hingham-ma.gov/police/records/{day[:4]}/{day[4:6]}/{day}.pdf"
        for day in LOG_DATES
    }
    sources["minneapolis"] = CITY_URL
    for day, url in sources.items():
        path = CAD / (day + ".pdf")
        if not path.exists():
            raw = subprocess.check_output(["curl", "-fsSL", "--max-time", "40", url])
            if not raw.startswith(b"%PDF"):
                raise ValueError("Unexpected log format")
            path.write_bytes(raw)


# Classify recorded reasons, never infer verification from the outcome field.
INCIDENT = {
    "M V CRASH WITH INJURIES",
    "STRUCTURE FIRE",
    "OUTSIDE FIRE",
    "ASSAULT",
    "MEDICAL EMERGENCY",
    "FIRE INVESTIGATION",
    "MISSING PERSON",
    "WELL BEING CHECK",
    "DISTURBANCE",
    "ERRATIC OPERATION",
    "TRAFFIC / ROAD HAZARD",
    "WIRES CALL",
    "THREAT TO PERSON OR PROPERTY",
}
OTHER = {
    "GENERAL INFO",
    "PROPERTY FOUND",
    "PARKING ISSUE",
    "SERVE DOCUMENT",
    "911 CALL",
    "PD INVESTIGATION",
    "LOCKOUT",
    "DPW / UTILITIES CALL OUT",
}
HEADER = re.compile(r"^\s*\d{2}-\d+\s+\d{4}\s+(\w+) - (.+?) {2,}", re.M)


def log_rows(text):
    from crisissignal.models.build import tokens

    headers = list(HEADER.finditer(text))
    for i, h in enumerate(headers):
        reason = h[2].strip()
        if h[1] not in {"911", "Phone"} or reason not in INCIDENT | OTHER:
            continue
        block = text[
            h.end() : headers[i + 1].start() if i + 1 < len(headers) else len(text)
        ]
        narrative = re.search(
            r"(?m)^ *Narrative: *\n([^\n]+(?:\n {12,}[^\n]+)*)", block
        )
        if not narrative:
            continue
        words = tokens(
            narrative[1].split("Narrative:")[0].split("Hingham Police Department")[0]
        )
        if len(words) < 4:
            continue
        yield " ".join(words), reason in INCIDENT


def dispatch_rows():
    from crisissignal.archives.intent_dataset import digest

    names = LOG_DATES + ["minneapolis"]
    raw = [(CAD / (d + ".pdf")).read_bytes() for d in names]
    if hashlib.sha256(b"".join(raw)).hexdigest() != LOG_HASH:
        raise ValueError("Historical log snapshots changed")
    seen = set()
    for day, buf in zip(names, raw):
        text = subprocess.check_output(
            ["pdftotext", "-layout", "-", "-"], input=buf
        ).decode()
        if day == "minneapolis":
            for call in text.split("911 CALL")[1:]:
                lines = re.findall(r"(?im)^Caller: *(.+)$", call)
                s = " ".join(" ".join(lines).lower().split()[:65])
                if s:
                    yield dict(text=s, tweet_id=digest(s), event=day, positive=None)
            continue
        for s, y in log_rows(text):
            if s in seen:
                continue
            seen.add(s)
            yield dict(text=s, tweet_id=digest(s), event=day, positive=y)


def city_holdout(year=2022):
    """Only historic IDs, dates, times, locations and general call categories."""
    for kind in ("shootings", "calls"):
        fetch(year, kind)
    for name, source, fields, where in (
        (
            "traffic",
            "d6zx-ckhd",
            "cad_evnt_id,add_ts,radio_code,latitude,longitude",
            f"create_date >= '{year}-06-01' AND create_date < '{year}-07-01' AND radio_code like '53%'",
        ),
        (
            "crashes",
            "h9gi-nx95",
            "collision_id,crash_date,crash_time,latitude,longitude",
            f"crash_date >= '{year}-06-01' AND crash_date < '{year}-07-01'",
        ),
    ):
        path = DATA / f"{name}{year}06.json"
        if path.exists():
            continue
        params = {"$select": fields, "$where": where, "$limit": 100000}
        url = f"https://data.cityofnewyork.us/resource/{source}.json?" + urlencode(
            params
        )
        buf = subprocess.check_output(["curl", "-fsSL", "--max-time", "160", url])
        n = len(json.loads(buf))
        if not 0 < n < 100000:
            raise ValueError("Incomplete city sample")
        path.write_bytes(buf)
        print(name, n)


if __name__ == "__main__":
    if "--logs" in sys.argv:
        fetch_logs()
    else:
        with ThreadPoolExecutor(4) as pool:
            jobs = [
                pool.submit(fetch, y, k)
                for y in (2023, 2024)
                for k in ("calls", "shootings")
            ]
            for job in jobs:
                job.result()
