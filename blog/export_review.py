"""Create a portable review HTML with embedded figures, including the GIF.

Usage: python3 blog/export_review.py /tmp/kuramoto-blog-review.html
The editable source and the separate Medium export keep their own asset paths.
"""
import argparse
import base64
import mimetypes
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    source = Path(__file__).resolve().parent / 'index.html'
    if args.output.resolve() == source:
        parser.error('Choose an output other than the editable source.')

    def embed(match):
        path = source.parent / match.group(2)
        mime = mimetypes.guess_type(path)[0]
        if mime not in ('image/png', 'image/jpeg', 'image/gif', 'image/svg+xml'):
            raise ValueError(f'Unsupported image: {path}')
        data = base64.b64encode(path.read_bytes()).decode('ascii')
        return f'{match.group(1)}data:{mime};base64,{data}"'

    html = re.sub(r'(<img\b[^>]*?\bsrc=")([^"]+)"', embed,
                  source.read_text(encoding='utf-8'))
    args.output.write_text(html, encoding='utf-8')
    print(f'Wrote {args.output} ({args.output.stat().st_size:,} bytes)')


if __name__ == '__main__':
    main()
