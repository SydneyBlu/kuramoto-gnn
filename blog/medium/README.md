# Medium version of the blog post

`index.html` is `../index.html` converted for Medium's editor by
`to_medium.py`. Medium has no tables, sub- or superscripts, SVG, or in-page
links. The converter writes sub- and superscripts as Unicode, equations as
block quotes, and Table 1 as a list. Figure 1, an inline SVG in the post,
becomes `figure1.png`, rendered with `rsvg-convert` (librsvg 2.36), which does
not draw SVG markers, so the arrowhead was drawn onto the PNG from the SVG's
geometry. The images load from this branch on GitHub.

    python to_medium.py ../index.html index.html \
        https://raw.githubusercontent.com/SydneyBlu/kuramoto-gnn/blog/blog

To create a Medium draft, open `index.html` in a browser, select the post
(Ctrl+A), copy, and paste it into a new Medium story. The draft stays
private until it is published.
