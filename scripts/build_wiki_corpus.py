#!/usr/bin/env python3
"""Собрать корпус из русской Википедии.

Два источника:

* ``--backend hf`` (по умолчанию) — дамп русской Википедии
  ``wikimedia/wikipedia`` (config ``20231101.ru``) через datasets-server
  Hugging Face. Работает стабильно и не упирается в rate limit Wikipedia API.
* ``--backend api`` — напрямую через MediaWiki API. Может отдавать HTTP 429,
  если с текущего IP уже было много запросов; скрипт умеет ждать Retry-After.

Пример:
    python scripts/build_wiki_corpus.py --out bench_corpus --target 400

Тексты сохраняются как отдельные .txt, служебная информация — в
ATTRIBUTION.json (загрузчик не индексирует .json: его нет в TEXT_EXT).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List

API = "https://ru.wikipedia.org/w/api.php"
HF_ROWS = "https://datasets-server.huggingface.co/rows"
HF_DATASET = "wikimedia/wikipedia"
HF_CONFIG = "20231101.ru"
DEFAULT_UA = "IR-coursework/1.0 (educational IR project; local run)"

DEFAULT_CATEGORIES = [
    "Категория:Программирование",
    "Категория:Машинное обучение",
    "Категория:Базы данных",
    "Категория:Компьютерные сети",
    "Категория:Операционные системы",
    "Категория:Алгоритмы",
    "Категория:Физика",
    "Категория:Биология",
    "Категория:Медицина",
    "Категория:Кулинария",
    "Категория:Музыка",
    "Категория:Футбол",
    "Категория:Литература",
    "Категория:Экономика",
    "Категория:Астрономия",
    "Категория:История России",
    "Категория:Языкознание",
    "Категория:Психология",
]

# Символы, недопустимые в именах файлов Windows.
BAD_FILENAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
SECTION_CUT = re.compile(
    r"\n(?:См\. также|Примечания|Литература|Ссылки|Источники|Библиография)\s*\n",
    re.IGNORECASE,
)
BAD_TITLE = re.compile(
    r"^(Список|Списки|Значения|Категория|Шаблон|Википедия|Портал|Служебная|"
    r"Файл|Обсуждение|Участник|Инкубатор|Проект)\b",
    re.IGNORECASE,
)


def _request_json(url: str, user_agent: str, retries: int = 5,
                  delay: float = 0.2) -> Dict:
    last_error = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": user_agent, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if delay:
                time.sleep(delay)
            return data
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code == 429:
                retry_after = exc.headers.get("Retry-After")
                wait = float(retry_after) if retry_after else 5.0 * (attempt + 1)
                print(f"  [429] лимит запросов, ждём {wait:.0f} с")
                time.sleep(wait)
                continue
            time.sleep(1.0 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            last_error = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Не удалось выполнить запрос: {last_error}")


def api(params: Dict, user_agent: str) -> Dict:
    query = dict(params)
    query["format"] = "json"
    query["formatversion"] = "2"
    return _request_json(API + "?" + urllib.parse.urlencode(query),
                         user_agent, delay=0.5)


def clean_text(text: str) -> str:
    """Убрать служебные разделы, лишние пустые строки и мусорные символы."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    text = SECTION_CUT.split(text, maxsplit=1)[0]
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = "".join(ch for ch in text if ch == "\n" or ch == "\t" or ord(ch) >= 32)
    return text.strip()


def truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    chunk = text[:max_chars]
    cut = max(chunk.rfind(". "), chunk.rfind(".\n"),
              chunk.rfind("! "), chunk.rfind("? "))
    if cut >= max_chars * 0.6:
        return chunk[:cut + 1].rstrip()
    return chunk.rsplit(" ", 1)[0].rstrip() + " …"


def filename_for(title: str, pageid: str, used: set) -> str:
    stem = BAD_FILENAME.sub("_", title).replace(" ", "_").strip("._")
    stem = stem[:80] or f"page_{pageid}"
    candidate = f"{stem}.txt"
    if candidate.lower() in used:
        candidate = f"{stem}_{pageid}.txt"
    used.add(candidate.lower())
    return candidate


def looks_like_disambiguation(text: str) -> bool:
    head = text[:600].lower()
    return "может означать" in head or "неоднозначность" in head


def accept_article(title: str, raw_text: str, min_chars: int) -> str | None:
    if not title or BAD_TITLE.search(title):
        return None
    text = clean_text(raw_text)
    if len(text) < min_chars or looks_like_disambiguation(text):
        return None
    return text


def write_manifest(out: Path, manifest: List[Dict], meta: Dict):
    data = {
        **meta,
        "retrieved": date.today().isoformat(),
        "license": "CC BY-SA 4.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "documents": len(manifest),
        "note": "Тексты статей распространяются по лицензии CC BY-SA 4.0; "
                "при использовании нужна ссылка на источник и указание лицензии.",
        "documents_meta": manifest,
    }
    (out / "ATTRIBUTION.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare_out(out: Path, force: bool) -> bool:
    if out.exists() and any(out.glob("*.txt")) and not force:
        print(f"В {out} уже есть .txt-файлы. Используйте --force, чтобы перезаписать.")
        return False
    out.mkdir(parents=True, exist_ok=True)
    if force:
        for path in out.glob("*.txt"):
            path.unlink()
        attribution = out / "ATTRIBUTION.json"
        if attribution.exists():
            attribution.unlink()
    return True


# ================= Hugging Face dump =================
def hf_rows(offset: int, length: int, user_agent: str, config: str) -> Dict:
    params = {
        "dataset": HF_DATASET,
        "config": config,
        "split": "train",
        "offset": offset,
        "length": length,
    }
    return _request_json(HF_ROWS + "?" + urllib.parse.urlencode(params),
                         user_agent, delay=0.15)


def build_hf(out: Path, target: int, min_chars: int, max_chars: int,
             user_agent: str, force: bool, config: str,
             seed: int, hf_length: int) -> int:
    if not prepare_out(out, force):
        return 0

    used_names = set()
    seen_titles = set()
    manifest = []
    first = hf_rows(0, min(hf_length, 10), user_agent, config)
    total = int(first.get("num_rows_total") or 0)
    if total <= 0:
        print("Не удалось определить размер датасета.")
        return 0
    print(f"[hf] {HF_DATASET} / {config}: {total} строк")

    # Стратифицированные смещения по всему датасету: так корпус не состоит
    # только из статей, созданных в один период.
    requests_needed = max(1, (target * 3 + hf_length - 1) // hf_length)
    step = max(1, total // requests_needed)
    rng = random.Random(seed)
    offsets = []
    for i in range(requests_needed):
        base = i * step
        upper = min(total - hf_length, base + step - 1)
        offsets.append(max(0, rng.randint(base, upper) if upper >= base else base))

    for k, offset in enumerate(offsets, 1):
        if len(manifest) >= target:
            break
        try:
            data = hf_rows(offset, hf_length, user_agent, config)
        except RuntimeError as exc:
            print(f"  [{k}/{len(offsets)}] offset {offset}: пропуск ({exc})")
            continue
        rows = data.get("rows", [])
        added = 0
        for item in rows:
            if len(manifest) >= target:
                break
            row = item.get("row", {})
            title = (row.get("title") or "").strip()
            if title.lower() in seen_titles:
                continue
            text = accept_article(title, row.get("text") or "", min_chars)
            if text is None:
                continue
            text = truncate(text, max_chars)
            pageid = str(row.get("id") or f"hf{offset}_{len(manifest)}")
            name = filename_for(title, pageid, used_names)
            (out / name).write_text(text + "\n", encoding="utf-8")
            seen_titles.add(title.lower())
            manifest.append({
                "file": name,
                "pageid": pageid,
                "title": title,
                "category": "Wikipedia",
                "url": row.get("url") or f"https://ru.wikipedia.org/?curid={pageid}",
                "chars": len(text),
            })
            added += 1
        print(f"  [{k}/{len(offsets)}] offset {offset}: +{added}, всего {len(manifest)}")

    write_manifest(out, manifest, {
        "source": "Русская Википедия",
        "backend": "huggingface",
        "dataset": HF_DATASET,
        "config": config,
        "documents_requested": target,
        "min_chars": min_chars,
        "max_chars": max_chars,
    })
    print(f"\nГотово: {len(manifest)} документов.")
    print(f"Корпус: {out.resolve()}")
    print(f"Атрибуция: {out / 'ATTRIBUTION.json'}")
    if len(manifest) < target:
        print(f"Внимание: цель {target}, получено {len(manifest)}. "
              "Можно увеличить --hf-length или --seed.")
    return len(manifest)


# ================= MediaWiki API =================
def category_members(category: str, limit: int, user_agent: str) -> List[str]:
    data = api({
        "action": "query",
        "list": "categorymembers",
        "cmtitle": category,
        "cmtype": "page",
        "cmlimit": str(min(limit, 500)),
    }, user_agent)
    members = data.get("query", {}).get("categorymembers", [])
    return [m["title"] for m in members if m.get("ns") == 0 and m.get("title")]


def fetch_extracts(titles: Iterable[str], user_agent: str,
                   batch_size: int = 10) -> List[Dict]:
    """Полные extracts пачками. exchars работает только с exlimit=1,
    поэтому текст ограничиваем локально."""
    result = []
    titles = list(titles)
    for start in range(0, len(titles), batch_size):
        chunk = titles[start:start + batch_size]
        data = api({
            "action": "query",
            "prop": "extracts|pageprops",
            "explaintext": "1",
            "exlimit": str(batch_size),
            "titles": "|".join(chunk),
            "redirects": "1",
        }, user_agent)
        result.extend(data.get("query", {}).get("pages", []))
    return result


def build_api(out: Path, target: int, per_category: int, min_chars: int,
              max_chars: int, categories: List[str], user_agent: str,
              force: bool, batch_size: int = 10) -> int:
    if not prepare_out(out, force):
        return 0

    used_names = set()
    seen_titles = set()
    manifest = []
    skipped = 0

    for category in categories:
        if len(manifest) >= target:
            break
        print(f"[категория] {category}")
        try:
            candidates = category_members(category, per_category * 4, user_agent)
        except RuntimeError as exc:
            print(f"  пропуск: {exc}")
            continue
        candidates = [t for t in candidates if t.lower() not in seen_titles]
        print(f"  кандидатов: {len(candidates)}")

        for start in range(0, len(candidates), batch_size):
            if len(manifest) >= target:
                break
            chunk = candidates[start:start + batch_size]
            try:
                pages = fetch_extracts(chunk, user_agent, batch_size)
            except RuntimeError as exc:
                print(f"  пропуск пачки: {exc}")
                continue

            for page in pages:
                if len(manifest) >= target:
                    break
                title = page.get("title", "")
                pageid = page.get("pageid")
                if not pageid or title.lower() in seen_titles:
                    continue
                props = page.get("pageprops") or {}
                if "disambiguation" in props:
                    skipped += 1
                    continue
                text = accept_article(title, page.get("extract", ""), min_chars)
                if text is None:
                    skipped += 1
                    continue
                text = truncate(text, max_chars)
                name = filename_for(title, str(pageid), used_names)
                (out / name).write_text(text + "\n", encoding="utf-8")
                seen_titles.add(title.lower())
                manifest.append({
                    "file": name,
                    "pageid": pageid,
                    "title": title,
                    "category": category.split(":", 1)[-1],
                    "url": f"https://ru.wikipedia.org/?curid={pageid}",
                    "chars": len(text),
                })

    write_manifest(out, manifest, {
        "source": "Русская Википедия (ru.wikipedia.org)",
        "backend": "mediawiki-api",
        "documents_requested": target,
        "categories": [c.split(":", 1)[-1] for c in categories],
        "min_chars": min_chars,
        "max_chars": max_chars,
        "skipped": skipped,
    })
    print(f"\nГотово: {len(manifest)} документов, пропущено {skipped}.")
    print(f"Корпус: {out.resolve()}")
    print(f"Атрибуция: {out / 'ATTRIBUTION.json'}")
    if len(manifest) < target:
        print(f"Внимание: цель {target}, получено {len(manifest)}. "
              "Можно увеличить --per-category или добавить категории.")
    return len(manifest)


def main():
    p = argparse.ArgumentParser(description="Сборка корпуса из русской Википедии")
    p.add_argument("--out", default="bench_corpus", help="папка для .txt")
    p.add_argument("--target", type=int, default=400, help="сколько документов нужно")
    p.add_argument("--backend", choices=("hf", "api"), default="hf",
                   help="hf — дамп через Hugging Face (стабильно), api — MediaWiki API")
    p.add_argument("--min-chars", type=int, default=500)
    p.add_argument("--max-chars", type=int, default=8000)
    p.add_argument("--seed", type=int, default=42, help="seed выбора смещений (hf)")
    p.add_argument("--hf-length", type=int, default=20,
                   help="сколько строк датасета запрашивать за раз (hf)")
    p.add_argument("--hf-config", default=HF_CONFIG,
                   help="конфиг датасета wikimedia/wikipedia")
    p.add_argument("--per-category", type=int, default=25,
                   help="сколько документов брать из одной категории (api)")
    p.add_argument("--batch-size", type=int, default=10,
                   help="сколько статей запрашивать за один вызов API (1..20)")
    p.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES)
    p.add_argument("--user-agent", default=DEFAULT_UA)
    p.add_argument("--force", action="store_true", help="перезаписать существующие .txt")
    a = p.parse_args()

    if a.target <= 0:
        sys.exit("--target должен быть положительным")
    if a.backend == "hf":
        build_hf(Path(a.out), a.target, a.min_chars, a.max_chars,
                 a.user_agent, a.force, a.hf_config, a.seed,
                 max(1, min(a.hf_length, 100)))
    else:
        batch_size = max(1, min(a.batch_size, 20))
        build_api(Path(a.out), a.target, a.per_category, a.min_chars,
                  a.max_chars, a.categories, a.user_agent, a.force, batch_size)


if __name__ == "__main__":
    main()
