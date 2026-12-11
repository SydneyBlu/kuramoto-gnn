"""Render the blog's display equations as PNGs for Medium, which has no math.

Each equation is typeset with LaTeX (latex and dvipng, with amsmath) and
placed on a white canvas as wide as the table images, so that Medium scales
all of them alike. The equation is typeset on one line with its number, which
is then moved to the right edge, so the number stays on the equation's
baseline. to_medium.py checks that the plain-text form recorded here (the alt
text) still matches blog/index.html, so re-render after editing an equation.

Usage: python render_equations.py [output directory]   (needs Pillow)
"""
import os
import subprocess
import sys
import tempfile

# Number: (LaTeX, plain text of the equation as to_medium.py writes it).
EQUATIONS = {
    1: (r'\frac{dx_i(t)}{dt} = \sum_j a_{ij}\,\bigl(x_j(t) - x_i(t)\bigr).',
        'dxᵢ(t)/dt = Σⱼ aᵢⱼ (xⱼ(t) − xᵢ(t)).'),
    2: (r'\frac{dx_i(t)}{dt} = \omega_i + K \sum_{j \in N(i) \cup \{i\}}'
        r' a_{ij} \sin\bigl(x_j(t) - x_i(t)\bigr).',
        'dxᵢ(t)/dt = ωᵢ + K Σ over j ∈ N(i) ∪ {i} of aᵢⱼ sin(xⱼ(t) − xᵢ(t)).'),
    3: (r'a_{ij} = \frac{1}{H} \sum_h'
        r' \operatorname*{softmax}_{j \in N(i) \cup \{i\}}'
        r' \left(\frac{q_i^h \cdot k_j^h}{\sqrt{d}}\right).',
        'aᵢⱼ = (1/H) Σₕ softmax over j ∈ N(i) ∪ {i} of (qᵢʰ · kⱼʰ / √d).'),
    4: (r'\sin(x_j - x_i) = \sin x_j \cos x_i - \cos x_j \sin x_i.',
        'sin(xⱼ − xᵢ) = sin xⱼ cos xᵢ − cos xⱼ sin xᵢ.'),
    5: (r'\frac{dx_i(t)}{dt} = x_i(0) + \sum_j a_{ij}\,'
        r'\bigl(x_j(t) - x_i(t)\bigr).',
        'dxᵢ(t)/dt = xᵢ(0) + Σⱼ aᵢⱼ (xⱼ(t) − xᵢ(t)).'),
}

WIDTH = 1296   # pixels, as table1.png and table2.png
DPI = 252      # 12 pt type then shows at about 22 px in Medium's 680 px column
PAD = 24       # pixels above and below the equation
MARGIN = 40    # pixels between the number and the right edge
GAP = 4        # em between equation and number when typeset on one line


def typeset(body, tmp, name):
    """Return the rendered image of a one-line LaTeX body."""
    tex = os.path.join(tmp, name + '.tex')
    with open(tex, 'w', encoding='utf-8') as f:
        f.write('\\documentclass[12pt]{article}\\usepackage{amsmath}'
                '\\pagestyle{empty}\\begin{document}\\noindent ' + body +
                '\\end{document}\n')
    subprocess.run(['latex', '-interaction=nonstopmode', '-halt-on-error',
                    name + '.tex'], cwd=tmp, check=True,
                   stdout=subprocess.DEVNULL)
    png = os.path.join(tmp, name + '.png')
    subprocess.run(['dvipng', '-q', '-T', 'tight', '-D', str(DPI), '-bg',
                    'White', '-o', png, name + '.dvi'], cwd=tmp, check=True,
                   stdout=subprocess.DEVNULL)
    return Image.open(png).convert('RGB')


def split_number(img, min_gap):
    """Split an image of "equation <gap> (n)" at its last wide white gap."""
    w, h = img.size
    px = img.load()
    blank = [all(px[x, y] == (255, 255, 255) for y in range(h))
             for x in range(w)]
    gaps, start = [], None
    for x, b in enumerate(blank + [False]):
        if b and start is None:
            start = x
        elif not b and start is not None:
            if x - start >= min_gap:
                gaps.append((start, x))
            start = None
    left, right = gaps[-1]
    return img.crop((0, 0, left, h)), img.crop((right, 0, w, h))


def main(out_dir):
    em = 12 * DPI / 72
    with tempfile.TemporaryDirectory() as tmp:
        for n, (latex, _) in EQUATIONS.items():
            # One line, so the number sits on the baseline of the equation:
            line = typeset(f'$\\displaystyle {latex}$\\hspace{{{GAP}em}}({n})',
                           tmp, f'eq{n}')
            eq, tag = split_number(line, int(0.8 * GAP * em))
            canvas = Image.new('RGB', (WIDTH, line.height + 2 * PAD), 'white')
            x = (WIDTH - eq.width) // 2
            tag_x = WIDTH - MARGIN - tag.width
            assert x + eq.width + 2 * MARGIN <= tag_x, f'({n}) is too wide'
            canvas.paste(eq, (x, PAD))
            canvas.paste(tag, (tag_x, PAD))
            path = os.path.join(out_dir, f'eq{n}.png')
            canvas.save(path, dpi=(DPI, DPI), optimize=True)
            print('Rendered', path, canvas.size)


if __name__ == '__main__':
    from PIL import Image
    main(sys.argv[1] if len(sys.argv) > 1 else
         os.path.dirname(os.path.abspath(__file__)))
