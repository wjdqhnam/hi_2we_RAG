import json
import os
import re
import sys

import pymupdf
import pymupdf4llm

sys.stdout.reconfigure(encoding="utf-8")
DIR = os.path.dirname(os.path.abspath(__file__))
PDF = os.path.join(DIR, "policy.pdf")
PAGES = os.path.join(DIR, "pages.json")
OUT = os.path.join(DIR, "chunks.json")

MAX = 500
TARGET = 450
OVERLAP = 150

# 목차(7~10쪽)는 조항 이름만 나열돼 있어 검색 잡음이 되므로 뺀다
SKIP_PAGES = set(range(7, 11))


def load_pages():
    if not os.path.exists(PAGES):
        pages = pymupdf4llm.to_markdown(PDF, page_chunks=True, use_ocr=False)
        json.dump([p["text"] for p in pages], open(PAGES, "w", encoding="utf-8"), ensure_ascii=False)
    return json.load(open(PAGES, encoding="utf-8"))


def sections():
    toc = [t for t in pymupdf.open(PDF).get_toc() if t[1] != "목차"]
    out = []
    for i, (_, title, start) in enumerate(toc):
        end = toc[i + 1][2] - 1 if i + 1 < len(toc) else 294
        out.append((title, start, max(start, end)))
    return out


def section_of(page, secs):
    name = "앞부분"
    for title, start, _ in secs:
        if page >= start:
            name = title
    return name


FOOTER = re.compile(
    r"^(\d{12,}|SHINHAN LIFE \d+|- ?\d+ ?-|\d{1,3}|.{0,60}\(무배당, 갱신형\)\s*\d*|\[별첨\d\].{0,40}\d+|.{0,30}특약Ⅱ?\s*\d+|```)$"
)


def clean_line(l):
    # 194~196쪽은 파서가 공백을 U+FFFD로 바꾸고 백틱으로 감싸 검색이 안 되므로 복구한다
    l = l.replace("�", " ").replace("`", "")
    l = re.sub(r"</?(u|b|i|sup|sub)>", "", l)
    l = l.replace("<br>", " ").replace("**", "")
    l = re.sub(r"^#+\s*", "", l)
    l = re.sub(r"^\s*[-*]\s+", "", l)
    if re.fullmatch(r"\|?[\s|:-]+\|?", l):
        return ""
    if l.startswith("|"):
        l = " | ".join(c.strip() for c in l.strip("|").split("|"))
    return re.sub(r"\s+", " ", l).strip()


def page_lines(text):
    lines = [clean_line(l) for l in text.split("\n")]
    lines = [l for l in lines if l and not re.fullmatch(r"SHINHAN LIFE \d+|\d{12,}|<!--.*-->|```|<향후 관련법령이 개정된 경우 개정된 내용을 적용합니다\.>|부표\d｜.*|별첨2 \[표 \d+\] 참조", l)]
    while lines and FOOTER.match(lines[-1]):
        lines.pop()
    return lines


HEAD = re.compile(r"^(제\d+조(의\d+)?\s|\[부표\d\]|\[별첨\d\]|\d+\.\s.{0,40}(법|령|규칙).{0,20}제\d+조|표 \d+\.)")


def split_long(line):
    if len(line) <= TARGET:
        return [line]
    parts, cur = [], ""
    for s in re.split(r"(?<=[.다\)])\s+", line):
        if cur and len(cur) + len(s) + 1 > TARGET:
            parts.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    parts.append(cur)
    return [p[i:i + TARGET] for p in parts for i in range(0, len(p), TARGET)]


def blocks(lines):
    # 조항·표 제목에서 새 블록을 시작한다
    cur, head = [], ""
    for l in lines:
        if HEAD.match(l) and cur:
            yield head, cur
            cur = []
        if re.match(r"^제\d+조(의\d+)?\s", l):
            head = l[:40]
        cur.append(l)
    if cur:
        yield head, cur


def merged(lines):
    # 150자 미만 블록은 채점에 불리하므로 다음 블록과 합친다
    acc_head, acc = "", []
    for head, ls in blocks(lines):
        if acc and len("\n".join(acc)) >= 200:
            yield acc_head, acc
            acc = []
        if not acc:
            acc_head = head
        acc += ls
    if acc:
        yield acc_head, acc


def is_toc(lines):
    # 간지·표지(글자 수 적음)와 특약별 목차 페이지를 뺀다
    joined = re.sub(r"\s", "", "".join(lines))
    if len(joined) < 120 or "약관목차" in joined[:40]:
        return True
    short = [l for l in lines if len(l) < 45 and re.match(r"^(제\d+(조|관)|\[부표)", l)]
    return len(lines) > 8 and len(short) / len(lines) > 0.5


def pack(head, lines):
    units = [u for l in lines for u in split_long(l)]
    out, cur = [], []
    for u in units:
        if cur and len("\n".join(cur + [u])) > TARGET:
            out.append(cur)
            keep = []
            for x in reversed(cur):
                if len("\n".join(keep + [x])) > OVERLAP:
                    break
                keep.insert(0, x)
            cur = keep
        cur.append(u)
    if cur and (not out or cur != out[-1][-len(cur):]):
        out.append(cur)
    return ["\n".join(c)[:MAX] for c in out]


def section_lines():
    pages, secs = load_pages(), sections()
    by_sec = {}
    for no, text in enumerate(pages, 1):
        if no in SKIP_PAGES:
            continue
        sec = section_of(no, secs)
        lines = page_lines(text)
        if is_toc(lines):
            continue
        title = re.sub(r"\s", "", re.sub(r"\(무배당, 갱신형\)", "", sec))
        for l in lines:
            # 쪽 중간에 끼어 추출된 바닥글(쪽 번호, 섹션 제목만 있는 줄)을 지운다
            bare = re.sub(r"\s|\(무배당,갱신형\)", "", l)
            if re.fullmatch(r"\d{1,3}", l) or (bare == title and by_sec.get(sec)):
                continue
            by_sec.setdefault(sec, []).append((no, l))
    return by_sec


def raw_table_chunks(start):
    # 표가 있는 쪽은 pymupdf4llm이 병합 셀 순서를 섞으므로 PDF 원문 텍스트 청크를 하나 더 만든다
    pages, secs, doc = load_pages(), sections(), pymupdf.open(PDF)
    out = []
    for no, md in enumerate(pages, 1):
        if no in SKIP_PAGES or md.count("\n|") < 3:
            continue
        lines = page_lines(doc[no - 1].get_text())
        if is_toc(lines):
            continue
        sec = section_of(no, secs)
        for head, ls in merged(lines):
            for text in pack(head, ls):
                if len(text) >= 30:
                    out.append({"id": f"c{start + len(out):05d}", "section": sec, "clause": head, "page": no, "text": text, "raw": True})
    return out


def main():
    by_sec = section_lines()
    chunks = []
    for sec, items in by_sec.items():
        page_at = {}
        for no, l in items:
            page_at.setdefault(l, no)
        for head, lines in merged([l for _, l in items]):
            for text in pack(head, lines):
                if len(text) < 30:
                    continue
                first = text.split("\n")[0]
                page = next((page_at[l] for l in lines if first.startswith(l[:20])), items[0][0])
                chunks.append({"id": f"c{len(chunks):05d}", "section": sec, "clause": head, "page": page, "text": text})
    if "--raw_tables" in sys.argv:
        chunks += raw_table_chunks(len(chunks))
    out = OUT.replace(".json", "_rt.json") if "--raw_tables" in sys.argv else OUT
    json.dump(chunks, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    lens = [len(c["text"]) for c in chunks]
    print(f"청크 {len(chunks)}개 · 평균 {sum(lens) / len(lens):.0f}자 · 150자 미만 {sum(l < 150 for l in lens)}개")


if __name__ == "__main__":
    main()
