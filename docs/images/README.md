# Documentation diagrams

The Markdown pages embed static SVG images to keep diagrams readable without
an interactive Mermaid viewer. SVG preserves sharp text when enlarged. Each
image has an opaque light background, embedded labels, a title and a description;
it requires no external fonts, scripts or rendering service.

Edit the layouts and labels in
[`tools/render_docs_diagrams.py`](../../tools/render_docs_diagrams.py), then run
from the repository root:

```sh
python3 tools/render_docs_diagrams.py
```

The generator uses only Python's standard library and produces deterministic
SVGs. Commit the generator and updated images together. Preview all three
images to check text wrapping, arrows and readability at Markdown page width.

- [End-to-end overview](nss-overview.svg)
- [Software architecture](nss-architecture.svg)
- [Runtime frame lifecycle](nss-frame-lifecycle.svg)
