"""
airway_twin_module.py
=====================
The "Airway Digital Twin" module — the clinical-facing consolidation of the
airway work, for demonstration in a hospital room.

WHY IT IS A COMPONENT AND NOT STREAMLIT WIDGETS
  Every interaction a clinician makes here — switching case, scrubbing a
  respiratory phase, toggling a layer, dragging the planning slider — would be
  a server rerun in native Streamlit, and a rerun spinner between a consultant's
  question and its answer is what kills a live demo. The whole interface is one
  self-contained page: state, geometry and rendering all live in the browser,
  and Streamlit's only job is to hand it the payload once.

OFFLINE BY CONSTRUCTION — measured, not assumed
  three.js and the Inter subset are vendored into `airway_twin/` and inlined, so
  THIS MODULE issues no network request. The rest of the platform loads three
  and vis-network from jsdelivr/unpkg, which is fine at a desk and a coin-flip
  on a hospital guest network.

  Two calls still leave the machine and they are Streamlit's, not this module's:
  its usage telemetry (`data.streamlit.io`, a Fivetran webhook) and the parent
  page's own Google Fonts request. Both are silenced by `.streamlit/config.toml`
  (`gatherUsageStats = false`); the font request only affects the Streamlit
  chrome around the component, never the console itself.

WHAT IT DELIBERATELY DOES NOT CONTAIN
  The endoscopy SfM reconstruction pipeline and the diffusion / world-model
  work each keep their own module. This one is the clinical read of the airway:
  recognise, segment across phases, measure, connect the evidence, plan.

Files:  airway_twin/app.html · app.css · app.js · three.min.js
Data:   mmkg_cache_airway_twin/payload.json  (build_airway_twin_payload.py)
"""
import os
import json

import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "airway_twin")
PAYLOAD = os.path.join(HERE, "mmkg_cache_airway_twin", "payload.json")

# The component is a fixed-height iframe; this is the height that keeps the
# three rails and the profile visible together on a 1080p projector without
# the operator scrolling mid-sentence.
DEFAULT_HEIGHT = 1180


def _read(name):
    with open(os.path.join(ASSETS, name), encoding="utf-8") as f:
        return f.read()


@st.cache_data(show_spinner=False)
def load_payload(path=PAYLOAD):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"cases": [], "study": {}, "disclaimer": ""}


@st.cache_data(show_spinner=False)
def _bundle():
    """Font + CSS + markup + vendored three + client, assembled once per process.

    Inter is inlined from `inter.css` rather than requested from Google Fonts.
    Streamlit loads Inter into the PARENT page, which never reaches a component
    iframe — so without this the console silently fell back to Segoe UI, and on
    a machine with no internet it always would.
    """
    return (_read("inter.css") + _read("app.css"),
            _read("app.html"), _read("three.min.js"), _read("app.js"))


def _chrome():
    """Give the component the full width of the page.

    The platform's default padding is right for document-style modules and
    wrong for a full-bleed clinical console — 200px of dead margin around a
    3-column layout is the difference between comfortable and cramped on a
    projector. Scoped to this module only.
    """
    st.markdown("""
    <style>
      section[data-testid="stMain"] .block-container{
        padding:.3rem .6rem 0 .6rem !important; max-width:100% !important;
      }
      /* the component iframe is titled "st.iframe" in this Streamlit build and
         "streamlit_component" in older ones — match either rather than pinning */
      div[data-testid="stElementContainer"]:has(iframe[title="st.iframe"]),
      div[data-testid="stElementContainer"]:has(iframe[title="streamlit_component"]){
        margin:0 !important;
      }
      /* components.html can only be given a FIXED pixel height, which on a 1080p
         projector left the footer and the phase scrubber below the fold. CSS is
         the only place the real viewport height is known, so the iframe is
         stretched here; the reserved space is the platform banner + module nav. */
      /* Taller than the viewport on purpose. The five panels each need real
         estate — a coronal CT squeezed into 150px is unreadable across a room —
         so the console is given a floor of 1100px and grows with the window
         rather than being capped by it. The page scrolls a little; the panels
         stay legible, which is the trade that matters for a demo. */
      iframe[title="st.iframe"], iframe[title="streamlit_component"]{
        height: max(calc(100vh - var(--atw-reserve, 150px)), 1100px) !important;
        min-height: 1100px !important;
      }
    </style>""", unsafe_allow_html=True)


def render(ctx=None, height=DEFAULT_HEIGHT):
    import streamlit.components.v1 as components

    payload = load_payload()
    if not payload.get("cases"):
        st.warning(
            "No payload yet — run `python build_airway_twin_payload.py`. "
            "The interface is complete and will render as soon as the file exists.")

    _chrome()
    css, html, three, js = _bundle()
    doc = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<style>{css}</style></head><body>"
        f"{html}"
        f"<script>window.__AIRWAY_TWIN__={json.dumps(payload)};</script>"
        f"<script>{three}</script>"
        f"<script>{js}</script>"
        "</body></html>"
    )
    components.html(doc, height=height, scrolling=False)
