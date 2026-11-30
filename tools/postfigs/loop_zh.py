#!/usr/bin/env python3
"""The Chinese version of the post "Move one edge, and the loop can become a solver", as a standalone page.

    python3 tools/postfigs/loop_zh.py [path to the source project's out/ folder]

Writes static/post/loop-fixed-point/zh/ (index.html, katex.min.css, fonts/), served at /post/loop-fixed-point/zh/.
The source project builds one bilingual page (out/index.html, default ~/Downloads/loop-fixed-point-blog/out).
This script keeps its Chinese article, styles and figure scripts as they are and changes only what the site needs:
the English article goes (the site post is the English version), the language switch becomes links to the site
and to the English post, the head gets a title, description and social tags, and the experiment files are the
ones served next to the English post. Every replacement must match exactly once, or the script stops.
"""
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'static', 'post', 'loop-fixed-point', 'zh')
SITE = 'https://richardli.xyz'
EN = '/post/loop-fixed-point/'
ZH = EN + 'zh/'
TITLE = '挪一条边，loop 就能变成求解器'
DATE = '2026-11-30'

NAV_CSS = '''
/* site links in place of the language switch */
.lang a { font-family: var(--font-head); font-weight: 500; font-size: 13px; color: var(--muted); text-decoration: none; border: 1px solid transparent; border-radius: 4px; padding: 4px 10px; }
.lang a:hover { color: var(--ink); }
.lang a.home { margin-right: auto; padding-left: 0; }
.lang a.other { color: var(--ink); border-color: var(--rule); }
.lang a.other:hover { border-color: var(--ink); }
'''


def once(text, old, new):
    assert text.count(old) == 1, '%d matches for %r' % (text.count(old), old[:60])
    return text.replace(old, new)


def cut(text, start, end):
    """Remove text[start marker .. end marker), each marker matching exactly once."""
    assert text.count(start) == 1 and text.count(end) == 1, (text.count(start), text.count(end), start[:40])
    i, j = text.index(start), text.index(end)
    assert i < j
    return text[:i] + text[j:]


def main():
    src = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '~/Downloads/loop-fixed-point-blog/out')
    with open(os.path.join(src, 'index.html'), encoding='utf-8') as fh:
        page = fh.read()

    dek = re.search(r'<article lang="zh-Hans" data-lang="zh">.*?<p class="dek">(.*?)</p>', page, flags=re.S).group(1)
    assert '<' not in dek and '"' not in dek, dek
    head = '''<title>%(title)s | Yingru Li</title>
<meta name="author" content="Yingru Li">
<meta name="description" content="%(dek)s">
<link rel="canonical" href="%(site)s%(zh)s">
<link rel="alternate" hreflang="zh-Hans" href="%(site)s%(zh)s">
<link rel="alternate" hreflang="en" href="%(site)s%(en)s">
<link rel="icon" href="/favicon.ico">
<meta property="og:type" content="article">
<meta property="og:site_name" content="Yingru Li">
<meta property="og:locale" content="zh_CN">
<meta property="og:url" content="%(site)s%(zh)s">
<meta property="og:title" content="%(title)s">
<meta property="og:description" content="%(dek)s">
<meta property="og:image" content="%(site)s%(en)sog.png">
<meta property="article:published_time" content="%(date)sT00:00:00+00:00">
<meta name="twitter:card" content="summary_large_image">''' % dict(title=TITLE, dek=dek, site=SITE, zh=ZH, en=EN, date=DATE)
    page = once(page, '<title>Loop Transformer 不动点视角 · Fixed-Point View</title>', head)
    page = once(page, '</style>\n</head>', NAV_CSS + '</style>\n</head>')

    page = cut(page, '<nav class="lang"', '<article lang="zh-Hans" data-lang="zh">')
    page = once(page, '<article lang="zh-Hans" data-lang="zh">', '''<nav class="lang" aria-label="站点导航">
  <a class="home" href="/">Yingru Li</a>
  <a class="other" href="%s" lang="en" hreflang="en">English</a>
</nav>
<article lang="zh-Hans" data-lang="zh">''' % EN)
    page = cut(page, '<article lang="en" data-lang="en">', '<footer>')
    footer = re.findall(r'<footer>2026-\d\d · v\d+</footer>', page)
    assert len(footer) == 1, footer
    page = once(page, footer[0],
                '<footer><a href="/">Yingru Li</a> · %s · <a href="%s" lang="en" hreflang="en">English version</a></footer>' % (DATE, EN))

    # The experiment files are the ones in the English post's bundle (the ledger is served there as ledger.md.txt).
    page = once(page, 'href="toy/ledger.md"', 'href="../toy/ledger.md.txt"')
    for name in ('model.py.txt', 'structural.py.txt', 'train.py.txt', 'runs.jsonl.txt'):
        page = once(page, 'href="toy/%s"' % name, 'href="../toy/%s"' % name)
        assert os.path.exists(os.path.join(ROOT, 'content', 'post', 'loop-fixed-point', 'toy', name)), name
    assert 'href="toy/' not in page

    # One language only: the page stays on data-lang="zh" and the switching code goes.
    page = cut(page, '  /* ---------- language ---------- */', '})();\n</script>\n</body>')
    assert '<html lang="zh-Hans" data-lang="zh">' in page and 'fp-lang' not in page
    assert page.count('<article ') == 1 and page.count('</article>') == 1

    os.makedirs(os.path.join(OUT, 'fonts'), exist_ok=True)
    with open(os.path.join(OUT, 'index.html'), 'w', encoding='utf-8') as fh:
        fh.write(page)
    shutil.copyfile(os.path.join(src, 'katex.min.css'), os.path.join(OUT, 'katex.min.css'))
    fonts = sorted(f for f in os.listdir(os.path.join(src, 'fonts')) if f.endswith('.woff2'))
    for f in fonts:
        shutil.copyfile(os.path.join(src, 'fonts', f), os.path.join(OUT, 'fonts', f))
    print(os.path.relpath(OUT, ROOT), '%d KB page, %d fonts' % (len(page.encode('utf-8')) // 1024, len(fonts)))


if __name__ == '__main__':
    main()
