"""Download the CC0 source photos listed in photos.csv, or rebuild that list from Wikimedia Commons."""

import argparse
import csv
import hashlib
import html
import re
import time
from pathlib import Path

import requests

API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "marktrace-bench/0.4 (https://github.com/Wassbdr/marktrace)"}
MANIFEST = Path(__file__).with_name("photos.csv")
FIELDS = ("split", "id", "topic", "title", "author", "licence", "page", "url", "sha256")
TOPICS = (
    "forest", "mountain", "beach", "river", "desert", "meadow", "flower", "tree bark", "rock formation",
    "bridge", "church", "street", "harbour", "market", "railway", "bicycle", "car", "boat",
    "bird", "cat", "horse", "insect", "bread", "fruit", "vegetables", "tools", "books", "textile",
    "staircase", "window", "roof", "snow", "lake", "waterfall", "sculpture", "ruins", "garden", "pottery",
)
SPLITS = (("train", 4), ("dev", 1), ("held-out", 2))
WIDTH = 960


def get(url: str, **params: str) -> requests.Response:
    for attempt in range(5):
        response = requests.get(url, params=params, headers=HEADERS, timeout=60)
        if response.status_code == 200:
            return response
        time.sleep(5 * (attempt + 1))
    response.raise_for_status()
    return response


def search(topic: str, wanted: int) -> list[dict[str, str]]:
    pages = get(
        API, action="query", format="json", generator="search", gsrnamespace="6", gsrlimit="50",
        gsrsearch=f'{topic} incategory:"CC-Zero" filemime:image/jpeg filew:>1600 fileh:>1200',
        prop="imageinfo", iiprop="url|extmetadata", iiurlwidth=str(WIDTH),
        iiextmetadatafilter="License|LicenseShortName|Artist",
    ).json().get("query", {}).get("pages", {})
    rows = []
    for page in sorted(pages.values(), key=lambda item: item["index"]):
        info = page["imageinfo"][0]
        meta = {key: value["value"] for key, value in info["extmetadata"].items()}
        if meta.get("License") != "cc0" or "Artist" not in meta:
            continue
        author = html.unescape(re.sub(r"<[^>]+>", "", meta["Artist"])).strip().replace("\n", " ")
        rows.append({
            "id": str(page["pageid"]), "topic": topic, "title": page["title"].removeprefix("File:"),
            "author": author[:80], "licence": "CC0 1.0", "page": info["descriptionurl"],
            "url": info["thumburl"].split("?")[0],
        })
    return rows[:wanted]


def build(root: Path) -> None:
    per_topic = sum(count for _, count in SPLITS)
    seen: set[str] = set()
    rows = []
    for topic in TOPICS:
        found = [row for row in search(topic, 3 * per_topic) if row["id"] not in seen]
        labels = [split for split, count in SPLITS for _ in range(count)]
        kept = []
        for row in found:
            if len(kept) == per_topic:
                break
            try:
                row["sha256"] = hashlib.sha256(download(row, root)).hexdigest()
            except requests.HTTPError:
                continue
            kept.append(row)
        for row, split in zip(kept, labels):
            seen.add(row["id"])
            rows.append({"split": split, **row})
        print(f"{topic}: {len(kept)} photos", flush=True)
    with MANIFEST.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: (row["split"], int(row["id"]))))


def download(row: dict[str, str], root: Path) -> bytes:
    path = root / f"{row['id']}.jpg"
    if not path.is_file():
        time.sleep(0.5)
        pending = path.with_suffix(".pending")
        pending.write_bytes(get(row["url"]).content)
        pending.replace(path)
    return path.read_bytes()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("task1_watermark_localisation/work/photos"))
    parser.add_argument("--build", action="store_true", help="query Commons again and rewrite photos.csv")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.build:
        build(args.out)
    with MANIFEST.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    changed = [row["title"] for row in rows if hashlib.sha256(download(row, args.out)).hexdigest() != row["sha256"]]
    print(f"{len(rows)} photos in {args.out}; {len(changed)} differ from the recorded SHA-256")
    for title in changed:
        print(f"re-rendered by Commons: {title}")


if __name__ == "__main__":
    main()
