"""
Shared per-candidate progress renderer used by both the parsing screen and the
evaluation screen, so they look identical: an overall progress bar + a single
"current candidate" panel with a short action checklist and a "k/N actions" counter.

Step lists are passed in per candidate (computed from the path actually taken), so
the denominator always matches what that candidate goes through.
"""

from __future__ import annotations

import streamlit as st


def render_candidate_progress(
    *,
    title: str,
    done: int,
    total: int,
    name: str,
    steps: list[str],
    current_idx: int,
) -> None:
    """Render an overall bar + the current candidate's action checklist."""
    if total > 0:
        st.progress(min(done / total, 1.0), text=f"{title}: {done} / {total} candidates")
    else:
        st.progress(0.0, text=title)

    if not name:
        return

    with st.container(border=True):
        st.markdown(f"**Current:** {name}")
        for i, step in enumerate(steps):
            if i < current_idx:
                st.markdown(f"✅ {step}")
            elif i == current_idx:
                st.markdown(f"🔄 **{step}**")
            else:
                st.markdown(f"⬜ {step}")
        n = len(steps)
        shown = min(current_idx + 1, n)
        st.caption(f"Action {shown} / {n}")
