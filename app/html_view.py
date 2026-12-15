"""HTML snippets for chunk boundaries and retrieved passages."""

import html

from rag_eval.dashboard import RetrievedChunkView, TextSegment

_PALETTE = (
    "#dbeafe",
    "#dcfce7",
    "#fef3c7",
    "#fce7f3",
    "#e0e7ff",
    "#ffedd5",
    "#ccfbf1",
    "#fee2e2",
)
_OVERLAP = (
    "background-image: repeating-linear-gradient("
    "45deg, #fde68a, #fde68a 6px, #fca5a5 6px, #fca5a5 12px);"
)


def render_segments(segments: list[TextSegment]) -> str:
    """Paint a window. Overlapping chunks get a hatched background."""
    colors: dict[str, str] = {}
    parts: list[str] = []
    for segment in segments:
        safe = html.escape(segment.text).replace("\n", "<br>")
        if not segment.chunk_ids:
            parts.append(safe)
            continue
        if len(segment.chunk_ids) > 1:
            style = _OVERLAP
        else:
            chunk_id = segment.chunk_ids[0]
            if chunk_id not in colors:
                colors[chunk_id] = _PALETTE[len(colors) % len(_PALETTE)]
            style = f"background: {colors[chunk_id]};"
        title = html.escape(", ".join(segment.chunk_ids))
        parts.append(
            f'<span title="{title}" style="{style} border-radius: 2px;">{safe}</span>'
        )
    body = "".join(parts)
    return f'<div style="line-height: 1.55;">{body}</div>'


def chunk_block(view: RetrievedChunkView) -> str:
    """One retrieved chunk. Evidence hits are green."""
    if view.missing:
        missing = html.escape(view.chunk_id)
        return f"<p>Chunk {missing} fehlt in der Datenbank. Score {view.score:.3f}.</p>"
    color = "#bbf7d0" if view.covers_evidence else "#f8fafc"
    body = html.escape(view.text).replace("\n", "<br>")
    title = html.escape(view.chunk_id)
    return (
        f'<div style="background:{color};color:#0f172a;padding:0.6rem 0.7rem;'
        f'margin-bottom:0.45rem;border-radius:8px;">'
        f"<strong>{view.score:.3f}</strong> · {title}<br>{body}</div>"
    )
