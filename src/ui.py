"""Visual identity for the Streamlit app: road-signage theme.

Palette comes from the road itself: concrete background, asphalt sidebar with
yellow lane markings, motorway-sign green for page titles, sign blue for key
numbers, and the three traffic-signal colours for Low / Medium / High.
Font: Overpass, a typeface derived from the Highway Gothic used on road signs.
"""
from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ASPHALT = "#23272E"
CONCRETE = "#EEF0EA"
SIGN_GREEN = "#0B6B47"
SIGN_BLUE = "#1D4E9E"
LANE_YELLOW = "#FFC72C"
SLATE = "#5B6472"
LEVEL_COLORS = {"Low": "#1FA35B", "Medium": "#F2A516", "High": "#E0412F"}
CHART_SEQUENCE = [SIGN_BLUE, SIGN_GREEN, "#F2A516", "#E0412F", "#7A5BB5", SLATE, "#2FA4B8"]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Overpass:wght@400;600;700;800;900&display=swap');

html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"],
.stMarkdown, .stButton button, .stDownloadButton button, input, textarea, select,
[data-testid="stMetric"], [data-baseweb="tab"] {{
    font-family: 'Overpass', 'Segoe UI', sans-serif !important;
}}
h1, h2, h3, h4 {{ font-family: 'Overpass', sans-serif !important; letter-spacing: -0.01em; }}
h2, h3 {{ font-weight: 800 !important; color: {ASPHALT}; }}
.block-container {{ padding-top: 2.2rem; max-width: 1180px; }}
[data-testid="stHeader"] {{ background: transparent; }}

/* ---------- sidebar: a stretch of asphalt with lane markings ---------- */
[data-testid="stSidebar"] {{
    background:
      repeating-linear-gradient(to bottom, {LANE_YELLOW} 0 26px, transparent 26px 52px) right 14px top 0 / 4px 100% no-repeat,
      {ASPHALT};
}}
[data-testid="stSidebar"] * {{ color: #E8EAE4; }}
[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"] {{ background: #fff; }}
[data-testid="stSidebar"] [data-testid="stSelectbox"] input,
[data-testid="stSidebar"] [data-testid="stSelectbox"] svg {{
    color: {ASPHALT} !important; -webkit-text-fill-color: {ASPHALT}; font-weight: 600;
}}
[data-testid="stSidebar"] .brand {{
    font-weight: 900; font-size: 1.45rem; line-height: 1.1; color: #fff;
    margin: 0.2rem 0 1.4rem;
}}
[data-testid="stSidebar"] .brand small {{
    display: block; font-weight: 600; font-size: 0.82rem; color: #AEB4BC; margin-top: 0.35rem;
}}
/* navigation radio -> sign plates */
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 6px; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] {{
    padding: 9px 12px; border-radius: 8px; margin-right: 26px; width: calc(100% - 26px);
    border: 2px solid transparent; transition: background .15s;
}}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {{ background: rgba(255,255,255,0.07); }}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {{
    background: {SIGN_GREEN}; border-color: #fff; box-shadow: 0 0 0 2px {SIGN_GREEN};
}}
[data-testid="stSidebar"] [data-testid="stRadioOption"] p {{ font-weight: 700; font-size: 0.98rem; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-focus-visible="true"] {{ outline: 2px solid {LANE_YELLOW}; }}

/* ---------- page title: motorway direction sign ---------- */
.sign {{
    background: {SIGN_GREEN}; color: #fff; border-radius: 14px;
    padding: 20px 26px 18px; margin-bottom: 1.4rem;
    box-shadow: inset 0 0 0 3px {SIGN_GREEN}, inset 0 0 0 6px #fff;
}}
.sign h1 {{ color: #fff !important; font-weight: 900; font-size: 2.05rem; margin: 0; padding: 0; line-height: 1.15; }}
.sign p {{ color: #D5EADF; margin: 6px 0 0; font-size: 1.02rem; max-width: 68ch; }}
.sign.hero h1 {{ font-size: 2.6rem; }}

/* ---------- number plates ---------- */
.plates {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 4px 0 18px; }}
.plate {{
    background: {SIGN_BLUE}; color: #fff; border-radius: 10px; padding: 14px 16px 12px;
    box-shadow: inset 0 0 0 2px {SIGN_BLUE}, inset 0 0 0 4px rgba(255,255,255,0.9);
}}
.plate .v {{ font-size: 2rem; font-weight: 900; line-height: 1; font-variant-numeric: tabular-nums; }}
.plate .l {{ font-size: 0.9rem; font-weight: 600; opacity: 0.88; margin-top: 6px; }}
.plate.quiet {{ background: #fff; color: {ASPHALT}; box-shadow: inset 0 0 0 2px #D5D9D0; }}
.plate.quiet .l {{ color: {SLATE}; opacity: 1; }}

/* ---------- traffic signal ---------- */
.signal-wrap {{ display: flex; gap: 22px; align-items: center; }}
.signal {{
    background: {ASPHALT}; border-radius: 22px; padding: 14px 12px; display: flex;
    flex-direction: column; gap: 12px; box-shadow: 0 10px 24px rgba(35,39,46,0.25);
}}
.lamp {{ width: 58px; height: 58px; border-radius: 50%; background: #3A3F47; }}
.signal-legend div {{ font-weight: 700; font-size: 1.02rem; margin: 4px 0; }}
.signal-legend span {{ font-weight: 400; color: {SLATE}; }}
@keyframes glow {{ from {{ filter: brightness(0.9); }} to {{ filter: brightness(1.18); }} }}
.lamp.on {{ animation: glow 1.6s ease-in-out infinite alternate; }}
@media (prefers-reduced-motion: reduce) {{ .lamp.on {{ animation: none; }} }}

/* ---------- pipeline drawn as a road ---------- */
.road {{
    position: relative; background: {ASPHALT}; border-radius: 12px; padding: 26px 18px 18px; margin: 8px 0 22px;
}}
.road::before {{
    content: ""; position: absolute; left: 18px; right: 18px; top: 46px; height: 4px;
    background: repeating-linear-gradient(to right, {LANE_YELLOW} 0 22px, transparent 22px 40px);
}}
.stops {{ position: relative; display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; }}
.stop {{ text-align: center; color: #E8EAE4; }}
.stop b {{
    display: inline-grid; place-items: center; width: 44px; height: 44px; border-radius: 50%;
    background: #fff; color: {ASPHALT}; font-weight: 900; font-size: 1.1rem; border: 4px solid {SIGN_GREEN};
}}
.stop h4 {{ color: #fff !important; font-size: 0.98rem; margin: 10px 0 2px; padding: 0; }}
.stop p {{ font-size: 0.8rem; color: #AEB4BC; margin: 0; line-height: 1.3; }}
@media (max-width: 760px) {{ .stops {{ grid-template-columns: repeat(2, 1fr); row-gap: 18px; }} .road::before {{ display: none; }} }}

.badge {{ display: inline-block; padding: 3px 14px; border-radius: 99px; color: #fff; font-weight: 800; }}

/* ---------- widgets ---------- */
.stButton button[kind="primary"], .stDownloadButton button {{ font-weight: 800; border-radius: 8px; }}
[data-baseweb="tab-list"] {{ gap: 4px; }}
[data-baseweb="tab"] {{ font-weight: 700; }}
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"] {{
    background: #fff; border-radius: 10px; padding: 6px;
}}
</style>
"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    tpl = go.layout.Template(pio.templates["plotly_white"])
    tpl.layout.font = dict(family="Overpass, sans-serif", color=ASPHALT, size=13)
    tpl.layout.colorway = CHART_SEQUENCE
    tpl.layout.paper_bgcolor = "#FFFFFF"
    tpl.layout.plot_bgcolor = "#FFFFFF"
    tpl.layout.title = dict(font=dict(size=16, family="Overpass, sans-serif", color=ASPHALT), x=0.01)
    tpl.layout.margin = dict(l=10, r=10, t=48, b=10)
    pio.templates["roadsign"] = tpl
    pio.templates.default = "roadsign"


def chart(fig, **kw) -> None:
    """Render a Plotly figure with our template (Streamlit's theme would override it)."""
    st.plotly_chart(fig, use_container_width=True, theme=None, **kw)


def page_header(title: str, subtitle: str = "", hero: bool = False) -> None:
    st.markdown(f'<div class="sign{" hero" if hero else ""}"><h1>{html.escape(title)}</h1>'
                + (f"<p>{html.escape(subtitle)}</p>" if subtitle else "") + "</div>",
                unsafe_allow_html=True)


def plates(items: list[tuple[str, str]], quiet_from: int | None = None) -> None:
    """Row of number plates. items = [(value, label)]; plates from index quiet_from are white."""
    cells = []
    for i, (value, label) in enumerate(items):
        cls = "plate quiet" if quiet_from is not None and i >= quiet_from else "plate"
        cells.append(f'<div class="{cls}"><div class="v">{html.escape(str(value))}</div>'
                     f'<div class="l">{html.escape(label)}</div></div>')
    st.markdown(f'<div class="plates">{"".join(cells)}</div>', unsafe_allow_html=True)


def badge(level: str) -> str:
    return f'<span class="badge" style="background:{LEVEL_COLORS.get(level, SLATE)}">{level}</span>'


def traffic_signal(shares: dict[str, float] | None) -> None:
    """Signal whose lamps glow in proportion to how often each level occurred."""
    lamps, legend = [], []
    for level in ["High", "Medium", "Low"]:
        share = (shares or {}).get(level, 0.0)
        col = LEVEL_COLORS[level]
        if share > 0:
            dominant = shares and share == max(shares.values())
            alpha = 1.0 if dominant else 0.3 + 0.5 * share
            style = (f"background:{col};opacity:{alpha:.2f};"
                     f"box-shadow:0 0 {int(10 + 30 * share)}px {col}")
            lamps.append(f'<div class="lamp{" on" if dominant else ""}" style="{style}"></div>')
        else:
            lamps.append('<div class="lamp"></div>')
        legend.append(f"<div>{level} <span>{share * 100:.0f}% of the time</span></div>" if shares
                      else f"<div>{level} <span>waiting for data</span></div>")
    st.markdown(f'<div class="signal-wrap"><div class="signal">{"".join(lamps)}</div>'
                f'<div class="signal-legend">{"".join(legend)}</div></div>', unsafe_allow_html=True)


def pipeline_road() -> None:
    stops = [("Frames", "OpenCV reads the video"), ("Detect", "YOLOv8 finds vehicles"),
             ("Track", "ByteTrack gives IDs"), ("Extract", "type, colour, direction"),
             ("Mine", "windows, K-Means, peaks"), ("Predict", "Random Forest, forecast")]
    html_stops = "".join(f'<div class="stop"><b>{i}</b><h4>{t}</h4><p>{d}</p></div>'
                         for i, (t, d) in enumerate(stops, 1))
    st.markdown(f'<div class="road"><div class="stops">{html_stops}</div></div>', unsafe_allow_html=True)


def sidebar_brand() -> None:
    st.sidebar.markdown('<div class="brand">Smart Traffic<br>Analytics'
                        '<small>Video analytics and data mining</small></div>', unsafe_allow_html=True)
