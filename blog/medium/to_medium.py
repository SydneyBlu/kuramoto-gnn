"""Converts the blog post (blog/index.html) into HTML that Medium accepts.

Medium has no tables, sub- or superscripts, SVG or in-page anchors, so:
* <sub>/<sup> become Unicode sub/superscripts (or ^(...) where none exist);
* display equations become block quotes with their number;
* the table becomes a bulleted list, one item per row;
* the inline SVG of Figure 1 becomes the PNG rendered from it (medium/figure1.png);
* relative image paths become absolute URLs of the public blog branch;
* captions move into their figures as <figcaption>;
* classes, ids, styles and in-page links are dropped.

Usage: python to_medium.py <index.html> <out.html> <image base URL>
"""
import html
import re
import sys

src, out, base = sys.argv[1], sys.argv[2], sys.argv[3].rstrip('/') + '/'
s = open(src, encoding='utf-8').read()
title = re.search(r'<h1>(.*?)</h1>', s, flags=re.S).group(1)
s = re.search(r'<main>(.*)</main>', s, flags=re.S).group(1)

SUB = {'i': 'ᵢ', 'j': 'ⱼ', 'ij': 'ᵢⱼ', 'h': 'ₕ'}
SUP = dict(zip('0123456789+−-()in', '⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁽⁾ⁱⁿ'))
s = re.sub(r'<sub>(.*?)</sub>',
           lambda m: SUB.get(m.group(1), '_' + m.group(1)), s)


def sup(m):
    t = m.group(1)
    if all(c in SUP for c in t):
        return ''.join(SUP[c] for c in t)
    return '^(' + t + ')'


s = re.sub(r'<sup>(.*?)</sup>', sup, s)
assert '<sub>' not in s and '<sup>' not in s

# Display equations: <div class="eq"><span class="m">...</span><span
# class="tag">(n)</span></div>
s = re.sub(
    r'<div class="eq"><span class="m">(.*?)</span>\s*'
    r'(?:<span class="tag">(.*?)</span>)?\s*</div>',
    lambda m: '<blockquote>' + m.group(1).strip() +
    (' ' + m.group(2) if m.group(2) else '') + '</blockquote>', s,
    flags=re.S)
assert 'class="eq"' not in s


def table(m):
    t = m.group(0)
    head = [re.sub(r'<[^>]+>', '', c).split(':')[0].strip()
            for c in re.findall(r'<th>(.*?)</th>', t, flags=re.S)]
    head = ['Official option' if h == 'Option matching the released code'
            else h for h in head]
    items = []
    for row in re.findall(r'<tr>(.*?)</tr>', t, flags=re.S):
        cells = re.findall(r'<td[^>]*>(.*?)</td>', row, flags=re.S)
        if not cells:
            continue
        rest = '; '.join(f'{h}: {c.strip()}'
                         for h, c in zip(head[1:], cells[1:]))
        items.append(f'<li><b>{cells[0].strip()}</b>. {rest}</li>')
    return '<ul>\n' + '\n'.join(items) + '\n</ul>'


s = re.sub(r'<table>.*?</table>', table, s, flags=re.S)

# Figure 1: the inline SVG, rendered to PNG by job V.
s = re.sub(
    r'<svg[^>]*aria-label="([^"]*)"[^>]*>.*?</svg>',
    lambda m: f'<img src="{base}medium/figure1.png" alt="{m.group(1)}">', s,
    flags=re.S)
assert '<svg' not in s

s = re.sub(r'<img src="(?!https?://)([^"]+)"', rf'<img src="{base}\1"', s)
s = re.sub(r'(<figure>.*?)</figure>\s*<p class="cap">(.*?)</p>',
           r'\1<figcaption>\2</figcaption></figure>', s, flags=re.S)
s = re.sub(r'<p class="(?:cap|codelabel)">(.*?)</p>', r'<p><em>\1</em></p>',
           s, flags=re.S)
s = re.sub(r'<p class="sub">(.*?)</p>', r'<h2>\1</h2>', s, flags=re.S)
s = re.sub(r'<div class="byline">(.*?)</div>', r'<p>\1</p>', s, flags=re.S)
s = re.sub(r'<a href="#[^"]*">(.*?)</a>', r'\1', s, flags=re.S)
s = re.sub(r'\s(?:class|id|style)="[^"]*"', '', s)
s = re.sub(r'</?div>', '', s)
s = re.sub(r'\n{3,}', '\n\n', s)
for bad in ('<table', '<svg', '<sub', '<sup', 'class=', 'href="#'):
    assert bad not in s, bad

page = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.unescape(re.sub(r"<[^>]+>", "", title))}</title>
<style>body{{max-width:44rem;margin:2rem auto;padding:0 1rem;
font:18px/1.6 Georgia,serif;background:#fff;color:#111}}
img{{max-width:100%}} pre{{overflow-x:auto;background:#f4f4f4;padding:1rem}}
figcaption{{font-size:.9rem;color:#555}}</style>
</head><body>
{s.strip()}
</body></html>
'''
open(out, 'w', encoding='utf-8').write(page)
print('images:', *re.findall(r'<img src="([^"]+)"', s), sep='\n  ')
