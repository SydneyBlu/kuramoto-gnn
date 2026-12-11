# Blog exports

The editable source is `../index.html`. Its figure paths are relative to the
blog directory, so sending that HTML alone omits its images.

## Portable review copy

From the repository root:

    python3 blog/export_review.py /tmp/kuramoto-blog-review.html

This single HTML file embeds all eight figures, including the two animated GIFs.
It preserves native tables, equations, styling, and navigation, and can be
shared without companion image files or an internet connection for figures.
Regenerate it after editing the source. It is for review, not Medium import.

## Medium export

From the repository root:

    python3 blog/medium/to_medium.py blog/index.html blog/medium/index.html \
        https://raw.githubusercontent.com/SydneyBlu/kuramoto-gnn/blog-rewrite/blog/

The converter uses the two pre-rendered table PNGs and the five equation
PNGs, each with a text alternative, converts sub/superscripts to Unicode,
and retains the section overview as plain text. Figure and table URLs point to
the public `blog-rewrite` branch. If table contents change, regenerate the
table PNGs using `render_tables.py` before exporting. If an equation changes,
update it in `render_equations.py` and run
`python blog/medium/render_equations.py` (LaTeX with amsmath, dvipng and
Pillow); the converter stops if the recorded text no longer matches the post.

Open `blog/medium/index.html`, copy the article, and paste into a private
Medium story. Check figures, table images, equations, code blocks, and GIF
playback after pasting; the local export does not verify Medium rendering.

The table assets follow the order of the post: the coupling controls, then the comparison with the paper's Cora result. Publish the updated HTML and table PNGs together; an older public image branch will not match the locally regenerated export.
