"""Explain why the evaluation approach is structured this way."""

from __future__ import annotations

import sys
from pathlib import Path

_APP = Path(__file__).resolve().parent
if _APP.name == "pages":
    _APP = _APP.parent
if str(_APP) not in sys.path:
    sys.path.insert(0, str(_APP))

import bootstrap  # noqa: E402

bootstrap.install()

import streamlit as st  # noqa: E402

from shell import explainer, markdown, open_page  # noqa: E402


def _main() -> None:
    open_page("Methodik")
    st.title("Methodik")
    explainer("methodik_why.md")
    st.markdown(markdown("methodik.md"), unsafe_allow_html=True)


_main()
