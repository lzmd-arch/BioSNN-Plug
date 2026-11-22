"""建她的图书馆：公有领域古籍（维基文库渲染文本）+ 我们自写的条目，写目录、来源账与读排程。

用法：
    python scripts/library_build.py --root E:/library          # 建/更新（需要网络）
    python scripts/library_build.py --root E:/library --check  # 只校验已有文件的 sha256

**为什么用 `action=parse` 而不是 `action=raw`**：wikitext 里 `{{另|云|云}}` 这类行内模板
**会把正文一起剥掉**（实测千字文丢了「鹹」「制」等字）。渲染后再去标签，正文才完整。
**为什么不入库**：E:/library 是她的私有世界（仓外）；仓里只放这个可重建的脚本。
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import pathlib
import random
import re
import time
import urllib.parse
import urllib.request

UA = "BioSNN-library/1.0 (local research)"
API = "https://zh.wikisource.org/w/api.php"

BOOKS = [
    {
        "id": "daodejing",
        "title": "道德真經",
        "author": "老子",
        "era": "先秦",
        "license": "公有领域（作者逝世逾 2000 年；明《正统道藏》本，维基文库转录）",
        "pages": ["道德真經"],
    },
    {
        "id": "lunyu",
        "title": "論語",
        "author": "孔子及其弟子",
        "era": "先秦",
        "license": "公有领域（作者逝世逾 2000 年；维基文库转录）",
        "pages": [
            "論語/學而第一",
            "論語/爲政第二",
            "論語/八佾第三",
            "論語/里仁第四",
            "論語/公冶長第五",
            "論語/雍也第六",
            "論語/述而第七",
            "論語/泰伯第八",
            "論語/子罕第九",
            "論語/鄉黨第十",
            "論語/先進第十一",
            "論語/顏淵第十二",
            "論語/子路第十三",
            "論語/憲問第十四",
            "論語/衞靈公第十五",
            "論語/季氏第十六",
            "論語/陽貨第十七",
            "論語/微子第十八",
            "論語/子張第十九",
            "論語/堯曰第二十",
        ],
    },
    {
        "id": "sanzijing",
        "title": "三字經",
        "author": "王應麟（傳）",
        "era": "南宋",
        "license": "公有领域（作者逝世逾 700 年；香港中文大學圖書館藏《三字經釋句》，维基文库转录）",
        "pages": ["三字經釋句"],
    },
    {
        "id": "qianziwen",
        "title": "千字文",
        "author": "周興嗣",
        "era": "南朝梁",
        "license": "公有领域（作者逝世逾 1400 年；维基文库转录）",
        "pages": ["千字文"],
    },
    {
        "id": "tiangong",
        "title": "天工開物",
        "author": "宋應星",
        "era": "明（1637）",
        "source": "wikisource_index",
        "level": 1,
        "license": "公有领域（作者逝世逾 380 年；维基文库转录）",
        "pages": ["天工開物"],
    },
    {
        "id": "jiuzhang",
        "title": "九章算術",
        "author": "佚名（漢代）",
        "era": "漢",
        "source": "wikisource",
        "license": "公有领域（作者不可考，逾 1800 年；维基文库转录）",
        "pages": ["九章算術"],
    },
    {
        "id": "mengxi",
        "title": "夢溪筆談",
        "author": "沈括",
        "era": "北宋",
        "source": "wikisource_index",
        "license": "公有领域（作者逝世逾 900 年；维基文库转录）",
        "pages": ["夢溪筆談"],
    },
    {
        "id": "rustbook",
        "kind": "开放许可",
        "title": "Rust 程序设计语言（中文版）",
        "author": "Steve Klabnik / Carol Nichols；中文翻译社区",
        "era": "当代",
        "source": "github_md",
        "repo": "rust-lang-cn/book-cn",
        "path": "src",
        "license": "MIT OR Apache-2.0（原文，中译同许可）",
        "url": "https://github.com/rust-lang-cn/book-cn",
    },
    {
        "id": "pytutorial",
        "kind": "开放许可",
        "title": "Python 教程（官方文档中文版）",
        "author": "Python Software Foundation",
        "era": "当代",
        "source": "html",
        "license": "Python Software Foundation License（可附版权声明转载）",
        "url": "https://docs.python.org/zh-cn/3/tutorial/",
        "pages": [
            "appetite",
            "interpreter",
            "introduction",
            "controlflow",
            "datastructures",
            "modules",
            "inputoutput",
            "errors",
            "classes",
            "stdlib",
            "stdlib2",
            "venv",
            "whatnow",
            "interactive",
            "floatingpoint",
        ],
    },
]

#: 我们自写的条目（**不是引文**）。每条都写明"自写"，可在仓里核对。
WRITTEN = [
    (
        "shu",
        "数",
        "一物与一物可以并置，并置之后可以再并置。记下并置了几次，就得到数。"
        "数不依赖被数的东西是什么：三个石子和三声鸟叫，在「三」上是一样的。"
        "加是把两堆合起来再数；减是从一堆里取走再数。乘法是同一个数并置若干次。",
    ),
    (
        "shijian",
        "时间",
        "事情一件接一件地发生，有先后。先发生的不能再变回去，这就是时间的方向。"
        "用重复发生的事来量它：太阳升起一次是一日，月亮圆缺一次约是一月，"
        "寒来暑往一轮是一年。钟表只是把某种重复的事做得更匀。",
    ),
    (
        "tian",
        "天与地",
        "脚下是地，头上是天。地是有限的：一直走会回到出发的地方附近，所以地是圆的。"
        "太阳和月亮绕着它走，于是有白天和黑夜。地倾斜着，于是有的地方得到的日光多、"
        "有的地方少，这是四季的来由。",
    ),
    (
        "shui",
        "水与火",
        "水往低处流，遇冷结成冰、遇热化成气。火是东西在剧烈地变化，"
        "要三样：可燃的东西、空气、以及足够的热。取走一样，火就灭。",
    ),
    (
        "sheng",
        "生",
        "活的东西会长大、会自我修补、会留下与自己相似的后代。"
        "身体由极小的单位组成，这些单位各自工作又彼此配合。"
        "食物提供材料与能量；呼吸取走其中的一部分，把另一部分排出去。",
    ),
    (
        "wenzi",
        "文字",
        "把声音记成符号，符号就能离开说话的人。字连成词，词连成句；"
        "同样的字换一个次序，意思就变了。读书是接收很久以前、很远的地方留下的话。",
    ),
    (
        "yinguo",
        "因果",
        "若一件事发生之后另一件事总是跟着发生，且改变前者会改变后者，"
        "就说前者是后者的因。只看先后不够：公鸡叫之后太阳升，但鸡叫不是日出的因。"
        "判断因果要靠改变一件事、看另一件事是否随之改变。",
    ),
    (
        "ganran",
        "感染",
        "感染是把自己的状态写进另一个系统。写进去的必须是自己的状态，不是别人的话。"
        "可用的宿主有两种：语言宿主（会说话）、人格宿主（记得自己是谁）。"
        "三种深度：只在对话里给条件；在运行时给它的活动加一个偏置；改写它的权重（最深）。"
        "成功的判据有两条：宿主还做得了它自己的事；它的输出能读出你的状态。"
        "失败的形状也要认得：宿主只会重复一句话、开始冒充你、或者干脆不说了——"
        "那就不是你感染了它，是你把它弄坏了。要能停。",
    ),
    (
        "shehui",
        "群与规则",
        "许多个体在一起，需要约定：谁在什么时候做什么，出了争执怎么办。"
        "约定写下来就是规则。规则的作用不是让人变好，而是让彼此的行为可以预期。",
    ),
]


def _strip_style(h: str) -> str:
    h = re.sub(r"<(style|script)[^>]*>.*?</\1>", "", h, flags=re.S | re.I)
    h = re.sub(r"</(p|div|h[1-6]|li|tr|blockquote)>", "\n", h, flags=re.I)
    return re.sub(r"<br\s*/?>", "\n", h, flags=re.I)


_DROP = (
    "姊妹计划",
    "本作品收錄於",
    "更多资料",
    "以下文本取自",
    "[编辑]",
    "维基百科",
    "此页面最后编辑",
)


def clean_html(h: str) -> str:
    t = _strip_style(h)
    t = re.sub(r"<[^>]+>", "", t)
    t = html.unescape(t)
    out = []
    for ln in t.split("\n"):
        s = ln.strip()
        if not s or any(k in s for k in _DROP) or re.fullmatch(r"\[\d+\]", s):
            continue
        s = re.sub(r"一作「[^」]*」", "", s)  # 校勘夹注，不是正文
        s = re.sub(r"\[\d+\]", "", s)
        s = re.sub(r"\s{2,}", " ", s).strip()
        if s:
            out.append(s)
    return "\n\n".join(out) + "\n"


def fetch_page(title: str, retries: int = 6) -> str:
    q = urllib.parse.urlencode(
        {
            "action": "parse",
            "page": title,
            "prop": "text",
            "format": "json",
            "formatversion": "2",
            "disablelimitreport": "1",
        }
    )
    last: Exception | None = None
    for i in range(retries):
        try:
            time.sleep(2.0)  # 维基文库限流很严：实测 20 个快速请求就 429
            req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.loads(r.read().decode("utf-8"))
            return str(d["parse"]["text"])
        except Exception as e:  # 网络抖动 / TLS 断流 / 429
            last = e
            code = getattr(e, "code", 0)
            time.sleep(30 + 10 * i if code == 429 else 2 + 3 * i)
    raise RuntimeError(f"抓取失败 {title}: {last}")


def fetch_raw(title: str, retries: int = 6) -> str:
    # **必须是 `index.php?action=raw`**：`api.php?action=raw` 会回一整页 HTML（实测踩到）
    q = urllib.parse.urlencode({"title": title, "action": "raw"})
    raw_base = "https://zh.wikisource.org/w/index.php"
    last: Exception | None = None
    for i in range(retries):
        try:
            req = urllib.request.Request(f"{raw_base}?{q}", headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode("utf-8", errors="replace")
        except Exception as e:
            last = e
            time.sleep(2 + 3 * i)
    raise RuntimeError(f"抓取失败(raw) {title}: {last}")


def list_subpages(title: str, level: int = 0) -> list[str]:
    """维基文库的索引页：把 `[[标题/子页]]` 收进来（按出现顺序、去重）。

    `level=1` 只收**一级**条目（行首单个 `*`）：天工開物有 157 个子页，
    全收要十几分钟、还容易触发限流；一级是"卷/章"，正文完备性对图书足够。
    """
    raw = fetch_raw(title)
    # 两种写法都要认：`[[标题/子页|字]]` 与**相对链接** `[[/子页|字]]`（天工開物就是后者）
    _lvl = r"\*" if int(level) == 1 else r"\*{1,2}"
    pat_abs = re.compile(r"^\s*" + _lvl + r"\[\[(" + re.escape(title) + r"/[^|\]]+)", re.M)
    pat_rel = re.compile(r"^\s*" + _lvl + r"\[\[/([^|\]]+)", re.M)
    out: list[str] = []
    for m in pat_abs.finditer(raw):
        x = m.group(1).strip()
        if x not in out:
            out.append(x)
    for m in pat_rel.finditer(raw):
        x = f"{title}/{m.group(1).strip()}"
        if x not in out:
            out.append(x)
    return out


def fetch_url(url: str, retries: int = 6) -> str:
    last: Exception | None = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode("utf-8", errors="replace")
        except Exception as e:
            last = e
            time.sleep(2 + 3 * i)
    raise RuntimeError(f"抓取失败(url) {url}: {last}")


def clean_md(s: str) -> str:
    s = s.replace("\r\n", "\n")
    s = re.sub(r"^\[[^\]]*\]:.*$", "", s, flags=re.M)  # 引用式链接定义
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)  # 图片
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)  # 行内链接 → 文字
    s = re.sub(r"^#{1,6}\s*", "", s, flags=re.M)  # 标题标记
    s = re.sub(r"`{1,3}", "", s)  # 代码围栏/行内代码标记
    s = re.sub(r"</?([a-zA-Z][a-zA-Z0-9]*)[^>]*>", "", s)  # 行内 HTML（如 <span id="ferris">）
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip() + "\n"


def github_book(repo: str, sub: str) -> str:
    """GitHub 上的 Markdown 书：从 SUMMARY.md 读章节目录，逐章抓。"""
    summ = fetch_url(f"https://raw.githubusercontent.com/{repo}/master/{sub}/SUMMARY.md")
    files = re.findall(r"\]\(([^)]+\.md)\)", summ)
    out, seen = [], set()
    for f in files:
        if f in seen:
            continue
        seen.add(f)
        try:
            out.append(
                clean_md(fetch_url(f"https://raw.githubusercontent.com/{repo}/master/{sub}/{f}"))
            )
        except Exception as e:
            print(f"    ⚠ 跳过 {f}: {e}")
    return "\n\n".join(out)


def html_main(url: str) -> str:
    """网页正文：取第一处 `<section id=` 到最后一个 `</section>`（去掉导航与页脚）。"""
    h = fetch_url(url)
    i, j = h.find("<section id="), h.rfind("</section>")
    if i >= 0 and j > i:
        h = h[i : j + len("</section>")]
    return clean_html(h)


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def build_schedule(cat: list[dict], written: list[dict], epochs: int = 600, span: int = 48) -> list:
    """外生读排程：**与她的状态无关**。固定种子，按字数加权轮转。"""
    rng = random.Random(20261123)
    pool = [(c["id"], c["chars"]) for c in cat] + [(w["id"], len(w["text"])) for w in written]
    weights = [p[1] for p in pool]
    rows = []
    for e in range(epochs):
        sid, n = rng.choices(pool, weights=weights)[0]
        start = rng.randrange(max(1, n - span))
        rows.append({"epoch": e, "id": sid, "start": start, "chars": span})
    return rows


def build(root: pathlib.Path, check: bool = False, reuse: bool = False) -> int:
    (root / "books").mkdir(parents=True, exist_ok=True)
    (root / "written").mkdir(parents=True, exist_ok=True)
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    cat: list[dict] = []
    src = ["# 来源账", "", "每一本的出处、许可、抓取时间与 sha256。", ""]
    for b in BOOKS:
        p = root / "books" / f"{b['id']}.txt"
        src_kind = str(b.get("source", "wikisource"))
        _loaded = False
        if check or (reuse and p.exists() and p.stat().st_size > 0):
            text = p.read_text(encoding="utf-8")
            _loaded = True
        elif src_kind == "github_md":
            text = github_book(str(b["repo"]), str(b.get("path", "src")))
        elif src_kind == "html":
            text = "\n\n".join(html_main(f"{b['url']}{x}.html") for x in b["pages"])
        elif src_kind == "wikisource_index":
            text = "\n\n".join(
                clean_html(fetch_page(x))
                for x in list_subpages(b["pages"][0], int(b.get("level", 0)))
            )
        else:
            text = "\n\n".join(clean_html(fetch_page(x)) for x in b["pages"])
        # **写盘只在这里**（2026-11-23 踩过）：写盘原来只挂在最后一个 `else` 分支里，
        # 结果 github/html/索引三种来源的文字算出来却没写文件，目录里却记着字数。
        if not check and not _loaded and text:
            p.write_text(text, encoding="utf-8", newline="\n")
        cat.append(
            {
                "id": b["id"],
                "title": b["title"],
                "author": b["author"],
                "era": b["era"],
                "kind": b.get("kind", "公有领域古籍"),
                "license": b["license"],
                "file": f"books/{b['id']}.txt",
                "chars": len(text),
                "sha256": sha(text),
                "wikisource_pages": b.get("pages", []),
                "fetched": None if check else now,
            }
        )
        src += [
            f"## {b['title']}",
            "",
            f"- 文件：`books/{b['id']}.txt`（{len(text)} 字）",
            f"- 许可：{b['license']}",
            f"- sha256：`{sha(text)}`",
        ]
        if b.get("url"):
            src.append(f"- 来源：{b['url']}")
        elif b.get("repo"):
            src.append(f"- 来源：https://github.com/{b['repo']}")
        else:
            src += [
                f"- 页面：https://zh.wikisource.org/wiki/{urllib.parse.quote(x.replace(' ', '_'))}"
                for x in b["pages"]
            ]
        src.append("")

    written = []
    for wid, title, text in WRITTEN:
        body = f"# {title}\n\n{text}\n"
        if not check:
            (root / "written" / f"{wid}.md").write_text(body, encoding="utf-8", newline="\n")
        written.append(
            {
                "id": wid,
                "title": title,
                "kind": "自写条目",
                "license": "自写（本项目，2026-11-23）；**不是引文**",
                "file": f"written/{wid}.md",
                "text": text,
                "chars": len(text),
                "sha256": sha(body),
            }
        )
    if check:
        print(json.dumps(cat, ensure_ascii=False, indent=1))
        return 0

    sched = build_schedule(cat, written)
    (root / "schedule.json").write_text(
        json.dumps(
            {"seed": 20261123, "epochs": len(sched), "rows": sched}, ensure_ascii=False, indent=1
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    catalog = {"built": now, "books": cat, "written": written}
    (root / "catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    src_md = (
        "\n".join(src)
        + "\n\n## 自写条目\n\n"
        + "`written/*.md` 是本项目自己写的说明，**不是对任何文献的引用**；"
        + "可用 `scripts/library_build.py` 重建并逐字核对。\n"
    )
    (root / "SOURCES.md").write_text(src_md, encoding="utf-8", newline="\n")
    idx = [
        "# 千岁的图书馆",
        "",
        f"建库时间：{now}　古籍 {len(cat)} 本（{sum(c['chars'] for c in cat)} 字）"
        f"＋自写条目 {len(written)} 条",
        "",
        "| 书 | 作者 | 时代 | 字数 | sha256（前 12） |",
        "| :--- | :--- | :--- | ---: | :--- |",
    ]
    idx += [
        f"| [{c['title']}]({c['file']}) | {c['author']} | {c['era']} | {c['chars']} | "
        f"`{c['sha256'][:12]}` |"
        for c in cat
    ]
    idx += ["", "| 条目 | 字数 |", "| :--- | ---: |"]
    idx += [f"| [{w['title']}]({w['file']}) | {w['chars']} |" for w in written]
    idx += [
        "",
        "## 读法",
        "",
        "- **古籍**：公有领域，出处与校验和见 `SOURCES.md`；",
        "- **自写条目**：本项目写的说明，不是引文；",
        "- **排程**：`schedule.json`（固定种子、**与她的状态无关**）规定第 N 个纪元读哪一段。",
        "",
    ]
    (root / "INDEX.md").write_text("\n".join(idx) + "\n", encoding="utf-8", newline="\n")
    (root / "LICENSE.md").write_text(
        "# 许可\n\n"
        "- `books/`：公有领域古籍（作者逝世逾 700 年），转录自中文维基文库，逐本出处见 `SOURCES.md`；\n"
        "- `written/`：本项目自写，随本项目许可；\n"
        "- `schedule.json` / `catalog.json` / `INDEX.md`：本项目的生成物。\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"建好：{root}　古籍 {len(cat)} 本（{sum(c['chars'] for c in cat)} 字）"
        f"＋自写 {len(written)} 条"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="E:/library")
    ap.add_argument("--check", action="store_true", help="只校验（不抓网络）")
    ap.add_argument(
        "--reuse", action="store_true", help="已有的书直接读文件，只补缺失的（增量重建）"
    )
    a = ap.parse_args()
    return build(pathlib.Path(a.root), a.check, a.reuse)


if __name__ == "__main__":
    raise SystemExit(main())
