#!/usr/bin/env python3
"""Animated figures for the post "What Averages the Noise?" (what-averages-the-noise).

    python3 tools/postfigs/watn.py

Writes static/figs/embed/watn-*.html, the pages that the {{< livefig "watn-<name>" >}} shortcode frames.

The figures are not written here. They are built by the post's own project (its `npm run build`), which keeps
the sources, the numeric checks and the browser tests. tools/postfigs/watn/ holds unmodified copies of that
build's output: watn.css, watn.js (one canvas engine and the six figures) and one HTML fragment per figure,
with the math in labels and captions already rendered to SVG. To update a figure, rebuild there, copy
dist/watn.css, dist/watn.js and dist/figures/*.html over tools/postfigs/watn/, and run this script.

What this script changes, so that a figure sits in the site's frame like the other slider figures:
  - the colour tokens become the site's figure palette (tools/postfigs/moe.py), on a transparent page;
  - the "Figure N" tag and the note under a figure are taken out; the post's caption carries both;
  - a citation inside a step caption keeps its number and loses its link, which cannot leave the frame;
  - autoplay starts when 70% of the figure is on screen. The engine compares the figure with the window's
    height to decide that, and inside a frame the window is the figure, so the screen's height is used;
  - the page reports its height to the parent with postMessage({h}), as the other embed pages do.
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'watn')
OUT = os.path.join(ROOT, 'static', 'figs', 'embed')

FONTS = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
         'family=IBM+Plex+Sans:wght@400;500;600&display=swap">')

# name of the embed page, the fragment it frames, and the page title
FIGS = [
    ('watn-draw', 'fig1-draw.html', 'A batch of responses, and where its gradient estimate lands'),
    ('watn-steps', 'fig2-steps.html', 'The outcome as a sum of steps, and the steps each token is charged for'),
    ('watn-cross', 'fig3-cross.html', 'The outcome weight against a critic, as the batch grows'),
    ('watn-len', 'fig4-len.html', 'The crossover batch against response length, for four critics'),
    ('watn-go', 'fig5-go.html', 'One Go position: policy gradient from finished games against one search'),
    ('watn-sft', 'fig6-sft.html', 'Reusing stored responses as the policy drifts'),
]

# The site's figure palette on the article's tokens. --card is the colour of the livefig frame, so the
# stage has no border of its own. --sig and --noise are the blue and orange of the post's formulas.
SITE_CSS = r'''
html,body{margin:0;padding:0;background:transparent}
.watn{--paper:#FAF8F3;--card:#FAF8F3;--ink:#161A22;--body:#3F4654;--muted:#666C78;--rule:#C9C2B2;--soft:#F0EDE4;
  --sig:#1D4ED8;--noise:#C2410C;--past:#9AA0AC;
  --display:"IBM Plex Sans",Arial,sans-serif;
  display:flow-root;padding:0 0 2px;font-family:var(--display);font-size:16px;line-height:1.45}
.watn>*{max-width:none}
.watn .fig{width:100%;margin:0}
.watn .stage{border:0;border-radius:6px}
.watn .caps{margin:0 4px;font-size:15.5px}
.watn .ctl{margin:0 4px}
.watn .ctl button{background:transparent}
'''

POST_JS = r'''
(function(){
  var wrap=document.getElementById('wrap');
  function post(){parent.postMessage({livefig:«NAME»,h:wrap.offsetHeight},'*')}
  window.addEventListener('resize',post);window.addEventListener('load',post);
  if('ResizeObserver' in window){new ResizeObserver(post).observe(wrap)}
  if(document.fonts&&document.fonts.ready){document.fonts.ready.then(post)}
  post();
})();
'''


def read(name):
    with open(os.path.join(SRC, name), encoding='utf-8') as f:
        return f.read()


def once(pattern, repl, text, what, flags=0):
    out, n = re.subn(pattern, repl, text, flags=flags)
    if n != 1:
        raise SystemExit('watn.py: expected one %s, found %d' % (what, n))
    return out


def engine():
    js = read('watn.js')
    # Inside a frame window.innerHeight is the figure's own height, which would always pick the low threshold.
    return once(r'window\.innerHeight \* 0\.85', '((window.screen && screen.availHeight) || 1e9) * 0.7', js,
                'autoplay threshold in watn.js')


def fragment(name):
    html = read(name)
    html = once(r'<span class="fno">Figure \d</span>', '', html, 'figure tag in ' + name)
    if 'class="fignote"' in html:
        # A note is either a paragraph after the controls or, in Figure 4, the last item of the control bar.
        if '<p class="fignote">' in html:
            html = once(r'<p class="fignote">.*?</p>\n', '', html, 'note in ' + name, re.S)
        else:
            html = once(r'<span class="fignote">.*</span>\n(</div>\n</figure>)', r'\1', html, 'note in ' + name, re.S)
    if 'fignote' in html:
        raise SystemExit('watn.py: a note is left in ' + name)
    html = re.sub(r'<a href="#ref-[a-z]+">(\d+)</a>', r'\1', html)
    if 'href=' in html:
        raise SystemExit('watn.py: a link is left in ' + name)
    return html.strip()


def main():
    css = read('watn.css').strip() + SITE_CSS
    js = engine()
    os.makedirs(OUT, exist_ok=True)
    for name, frag, title in FIGS:
        page = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
                '<title>%s</title>\n%s\n<style>\n%s</style></head><body>\n'
                '<div id="wrap" class="watn" data-watn>\n%s\n</div>\n'
                '<script>\n%s</script>\n<script>%s</script>\n</body></html>\n') % (
                    title, FONTS, css, fragment(frag), js, POST_JS.replace('«NAME»', '"%s"' % name))
        path = os.path.join(OUT, name + '.html')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(page)
        print('%s  %d bytes' % (os.path.relpath(path, ROOT), len(page.encode('utf-8'))))


if __name__ == '__main__':
    main()
