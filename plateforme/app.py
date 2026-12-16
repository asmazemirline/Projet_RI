"""Plateforme de Recherche d'Information – collection MED (M2 SII, USTHB).

Lancer depuis la racine du dépôt (le dossier qui contient Les_modeles et plateforme) :
    streamlit run plateforme/app.py
"""

import html
import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

# --- accès au package ir_search ------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent / "Les_modeles"
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

from ir_search import evaluation, loader, pipeline, preprocessing, queries  # noqa: E402
from ir_search.config import DCG_CUTOFF, EVAL_CUTOFFS, Paths  # noqa: E402
from ir_search.models import MODEL_FACTORIES  # noqa: E402

st.set_page_config(page_title="Moteur de RI – MED", layout="wide")

# --- libellés et formules --------------------------------------------------------
LABELS = {
    "vsm": "VSM (cosinus TF-IDF)",
    "lsi": "LSI (k = 100)",
    "bir_classic": "BIR classique",
    "bir_classic_rel": "BIR classique + pertinence",
    "bir_extended": "BIR étendu",
    "bir_extended_rel": "BIR étendu + pertinence",
    "lm_jm": "Modèle de langue – Jelinek-Mercer",
    "lm_dirichlet": "Modèle de langue – Dirichlet",
    "lm_laplace": "Modèle de langue – Laplace",
    "bm25": "BM25",
    "lm_mle": "Modèle de langue – MLE (sans lissage)",
    "ltr_pointwise": "LTR – Pointwise (régression logistique)",
    "ltr_pairwise": "LTR – Pairwise (RankSVM)",
    "ltr_listwise": "LTR – Listwise (LambdaMART)",
}

FORMULAS = {
    "vsm": (r"\mathrm{RSV}(q,d)=\frac{\sum_t w_{t,q}\,w_{t,d}}{\sqrt{\sum_t w_{t,q}^2}\sqrt{\sum_t w_{t,d}^2}}",
            "Cosinus entre le vecteur TF-IDF de la requête et celui du document."),
    "lsi": (r"A \approx U_k \Sigma_k V_k^T",
            "Documents et requête projetés dans un espace de k = 100 concepts, puis cosinus."),
    "bir_classic": (r"\mathrm{RSV}(q,d)=\sum_{t\in q\cap d}\log\frac{N-n_t+0.5}{n_t+0.5}",
                    "Sans données de pertinence : seule la rareté des termes compte (N, n_t)."),
    "bir_classic_rel": (r"\mathrm{RSV}(q,d)=\sum_{t\in q\cap d}\log\frac{(r_t+0.5)(N-n_t-R+r_t+0.5)}{(R-r_t+0.5)(n_t-r_t+0.5)}",
                        "Avec MED.REL : R documents pertinents, dont r_t contiennent le terme. Version optimiste, "
                        "puisque MED.REL sert aussi à l'évaluation."),
    "bir_extended": (r"\mathrm{RSV}(q,d)=\sum_{t} w_{t,d}\cdot qtf_t\cdot\log\frac{N-n_t+0.5}{n_t+0.5}",
                     "BIR pondéré par le poids du terme dans le document (diapo 34, chapitre 6)."),
    "bir_extended_rel": (r"\mathrm{RSV}(q,d)=\sum_{t} w_{t,d}\cdot qtf_t\cdot\log\frac{(r_t+0.5)(N-n_t-R+r_t+0.5)}{(R-r_t+0.5)(n_t-r_t+0.5)}",
                         "BIR étendu avec jugements de pertinence."),
    "lm_jm": (r"P(w|d)=\lambda\frac{tf(w,d)}{|d|}+(1-\lambda)\frac{cf(w)}{|C|}\;,\;\; \mathrm{score}=\sum_w \log P(w|d)",
              "Lissage par interpolation linéaire avec le modèle de la collection (λ = 0.2)."),
    "lm_dirichlet": (r"P(w|d)=\frac{tf(w,d)+\mu\,P(w|C)}{|d|+\mu}",
                     "Lissage de Dirichlet avec μ = 0.3 × longueur moyenne des documents."),
    "lm_laplace": (r"P(w|d)=\frac{tf(w,d)+1}{|d|+|V|}",
                   "Lissage de Laplace (add-one)."),
    "bm25": (r"\mathrm{RSV}(q,d)=\sum_{t\in q}\log\frac{N-n_t+0.5}{n_t+0.5}\cdot\frac{(k_1+1)\,tf_t}{k_1\left((1-b)+b\frac{dl}{avdl}\right)+tf_t}",
             "Fréquence du terme saturée par k1 (1.2), normalisation par la longueur du document via b (0.75), "
             "et IDF probabiliste (chapitre 6, diapo 41)."),
    "lm_mle": (r"P(w|d)=\frac{tf(w,d)}{|d|}\;,\;\; \mathrm{RSV}(q,d)=\prod_{w\in q} P(w|d)",
               "Estimation du maximum de vraisemblance, sans lissage : un seul terme absent du document "
               "donne un score nul."),
}

METRIC_NAMES = {"AP": "MAP", "iAP": "MAP interpolée", "RR": "MRR"}

# --- apparence (uniquement visuel : aucun calcul ici) --------------------------------
PINK, VIOLET, INK, MUTED, LINE = "#db2777", "#7c3aed", "#3b0a2a", "#7a5a6e", "#f3d6e6"
PALETTE = ["#db2777", "#7c3aed", "#0ea5e9", "#10b981", "#f59e0b", "#ef4444",
           "#6366f1", "#14b8a6", "#c026d3", "#f97316", "#64748b", "#84cc16",
           "#0f766e", "#be185d"]

FAMILIES = {
    "vsm": "Algébrique", "lsi": "Algébrique",
    "bir_classic": "Probabiliste", "bir_classic_rel": "Probabiliste",
    "bir_extended": "Probabiliste", "bir_extended_rel": "Probabiliste", "bm25": "Probabiliste",
    "lm_jm": "Modèle de langue", "lm_dirichlet": "Modèle de langue",
    "lm_laplace": "Modèle de langue", "lm_mle": "Modèle de langue",
}
FAMILY_COLORS = {"Algébrique": "#0ea5e9", "Probabiliste": "#7c3aed",
                 "Modèle de langue": "#db2777", "Learning to Rank": "#10b981", "Autre": "#64748b"}


def family(name: str) -> str:
    if name.startswith("ltr_"):
        return "Learning to Rank"
    return FAMILIES.get(name, "Autre")


st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, .stApp, [class*="css"], .stMarkdown, button, input, textarea, select {{font-family: 'Poppins', sans-serif;}}

/* fond et texte */
.stApp {{background: radial-gradient(1200px 600px at 10% -10%, #ffe4f1 0%, transparent 60%),
                     radial-gradient(1000px 500px at 110% 0%, #ede4ff 0%, transparent 55%),
                     #fdf8fb;}}
.stApp p, .stApp label, .stApp li, h1, h2, h3, h4, h5 {{color: {INK};}}
.block-container {{padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1280px;}}
header[data-testid="stHeader"] {{background: transparent;}}
.stDeployButton, [data-testid="stAppDeployButton"], #MainMenu, footer {{visibility: hidden;}}

/* barre latérale */
[data-testid="stSidebar"] {{background: linear-gradient(185deg, #fff 0%, #fdf0f7 55%, #f5eeff 100%);
                            border-right: 1px solid {LINE};}}
[data-testid="stSidebar"] * {{color: {INK};}}
.brand {{display: flex; align-items: center; gap: .7rem; margin: .2rem 0 1.2rem 0;}}
.brand .logo {{width: 44px; height: 44px; border-radius: 14px; display: grid; place-items: center;
               background: linear-gradient(135deg, {PINK}, {VIOLET}); color: #fff !important; font-size: 1.3rem;
               box-shadow: 0 6px 16px rgba(219, 39, 119, .30);}}
.brand .t {{font-weight: 700; line-height: 1.1; font-size: 1.02rem;}}
.brand .s {{font-size: .78rem; color: {MUTED} !important;}}
.side-title {{font-size: .72rem; letter-spacing: .08em; text-transform: uppercase; font-weight: 600;
              color: {MUTED} !important; margin: 1.1rem 0 .3rem 0;}}
.fam-pill {{display: inline-block; padding: .12rem .65rem; border-radius: 999px; font-size: .74rem;
            font-weight: 600; color: #fff !important;}}
.side-note {{background: #fff; border: 1px solid {LINE}; border-radius: 14px; padding: .7rem .85rem;
             font-size: .8rem; line-height: 1.45; color: {MUTED} !important;}}

/* bandeau */
.hero {{position: relative; overflow: hidden; border-radius: 26px; padding: 1.9rem 2.3rem 1.6rem 2.3rem;
        margin-bottom: 1.3rem; background: linear-gradient(120deg, #ec4899 0%, #db2777 38%, #8b5cf6 100%);
        box-shadow: 0 18px 40px rgba(219, 39, 119, .25);}}
.hero:after {{content: ""; position: absolute; right: -80px; top: -90px; width: 320px; height: 320px;
              border-radius: 50%; background: rgba(255,255,255,.12);}}
.hero .kicker {{color: rgba(255,255,255,.85) !important; font-size: .78rem; letter-spacing: .12em;
                text-transform: uppercase; font-weight: 600; margin: 0;}}
.hero .title {{color: #fff !important; font-size: 2.05rem; font-weight: 700; margin: .15rem 0 .2rem 0; line-height: 1.2;}}
.hero .sub {{color: rgba(255,255,255,.92) !important; margin: 0 0 1.1rem 0; font-size: .95rem;}}
.chips {{display: flex; flex-wrap: wrap; gap: .6rem; position: relative; z-index: 1;}}
.chip {{background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35); backdrop-filter: blur(6px);
        border-radius: 16px; padding: .5rem .95rem; min-width: 120px;}}
.chip .v {{color: #fff !important; font-weight: 700; font-size: 1.25rem; line-height: 1.1;}}
.chip .l {{color: rgba(255,255,255,.88) !important; font-size: .74rem;}}

/* onglets (sélecteurs compatibles anciennes et nouvelles versions de Streamlit) */
.stTabs [role="tablist"] {{gap: .35rem; background: rgba(255,255,255,.8); padding: .35rem; border-radius: 999px;
                           border: 1px solid {LINE}; width: fit-content; max-width: 100%; overflow-x: auto;
                           box-shadow: 0 4px 14px rgba(219, 39, 119, .06);}}
.stTabs [role="tab"] {{height: auto; border-radius: 999px; padding: .5rem 1.2rem; background: transparent;
                       border: none; margin: 0; white-space: nowrap;}}
.stTabs [role="tab"] p {{font-weight: 500; font-size: .92rem; margin: 0;}}
.stTabs [role="tab"]:hover {{background: #fdf0f7;}}
.stTabs [role="tab"][aria-selected="true"] {{background: linear-gradient(120deg, {PINK}, {VIOLET}) !important;
                                             box-shadow: 0 4px 12px rgba(219, 39, 119, .28);}}
.stTabs [role="tab"][aria-selected="true"] p {{color: #fff !important;}}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{display: none !important;}}
.stTabs [role="tab"], .stTabs [role="tablist"] {{border-bottom: none !important; box-shadow: none;}}
.stTabs [role="tab"]:after, .stTabs [role="tab"]:before {{display: none !important;}}
.stTabs [role="tablist"] > div:not([role="tab"]) {{display: none;}}
.stTabs [role="tabpanel"] {{padding-top: 1.2rem;}}

/* cartes KPI */
.kpis {{display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: .85rem; margin: .2rem 0 .6rem 0;}}
.kpi {{background: #fff; border: 1px solid {LINE}; border-radius: 18px; padding: .95rem 1.1rem;
       box-shadow: 0 6px 18px rgba(219, 39, 119, .07); position: relative; overflow: hidden;}}
.kpi .l {{font-size: .78rem; color: {MUTED}; font-weight: 500;}}
.kpi .v {{font-size: 1.75rem; font-weight: 700; color: {INK}; line-height: 1.25;}}
.kpi .s {{font-size: .78rem; color: {VIOLET}; font-weight: 500; margin-top: .1rem;}}
.kpis.small {{grid-template-columns: 1fr 1fr; gap: .5rem;}}
.kpis.small .kpi {{padding: .6rem .75rem; border-radius: 14px;}}
.kpis.small .v {{font-size: 1.2rem;}}

/* titres de section */
.section {{display: flex; align-items: center; gap: .55rem; margin: 1.3rem 0 .6rem 0;}}
.section .bar {{width: 6px; height: 22px; border-radius: 4px; background: linear-gradient({PINK}, {VIOLET});}}
.section .txt {{font-weight: 600; font-size: 1.08rem; color: {INK};}}
.section .hint {{font-size: .8rem; color: {MUTED}; margin-left: .3rem;}}

/* cartes de métriques */
[data-testid="stMetric"] {{background: #fff; border: 1px solid {LINE}; border-radius: 18px; padding: .9rem 1.15rem;
                          box-shadow: 0 6px 18px rgba(219, 39, 119, .07);}}
[data-testid="stMetricValue"] {{color: {INK}; font-weight: 700;}}
[data-testid="stMetricLabel"] p {{color: {MUTED} !important; font-size: .82rem;}}

/* widgets */
.stButton > button {{background: linear-gradient(120deg, {PINK}, {VIOLET}); color: #fff; border: none;
                     border-radius: 999px; padding: .5rem 1.5rem; font-weight: 600;
                     box-shadow: 0 6px 16px rgba(219, 39, 119, .25);}}
.stButton > button:hover {{filter: brightness(1.06); color: #fff;}}
.stButton > button p {{color: #fff !important;}}
span[data-baseweb="tag"] {{background: #fce7f3 !important; border: 1px solid #f9a8d4;}}
span[data-baseweb="tag"] span {{color: {INK} !important;}}
div[data-baseweb="select"] > div, .stTextInput input, .stTextArea textarea {{border-radius: 12px !important;}}
[data-testid="stExpander"] {{background: #fff; border: 1px solid {LINE}; border-radius: 16px;}}
[data-testid="stDataFrame"] {{border: 1px solid {LINE}; border-radius: 14px; overflow: hidden;}}
[data-testid="stImage"] img {{border-radius: 16px; border: 1px solid {LINE};}}
.chart-card {{background: #fff; border: 1px solid {LINE}; border-radius: 18px; padding: .4rem .8rem;}}

/* résultats de recherche */
.doc-card {{background: #fff; border: 1px solid {LINE}; border-radius: 18px; padding: 1rem 1.2rem .95rem 1.2rem;
            margin-bottom: .75rem; box-shadow: 0 4px 14px rgba(59, 10, 42, .05); transition: transform .12s;}}
.doc-card:hover {{transform: translateY(-1px); box-shadow: 0 10px 24px rgba(219, 39, 119, .12);}}
.doc-card.rel {{border-left: 6px solid {PINK}; background: linear-gradient(90deg, #fff1f8 0%, #fff 60%);}}
.doc-card .head {{margin-bottom: .45rem; display: flex; justify-content: space-between; align-items: center; gap: 1rem;}}
.doc-card .name {{font-weight: 600; color: {INK};}}
.rank {{display: inline-grid; place-items: center; min-width: 2.1rem; height: 1.6rem; border-radius: 999px;
        background: #ede9fe; color: {VIOLET}; font-weight: 700; font-size: .8rem; margin-right: .6rem;}}
.badge {{background: {PINK}; color: #fff; border-radius: 999px; padding: .1rem .6rem; font-size: .7rem;
         font-weight: 600; margin-left: .55rem; vertical-align: middle;}}
.score {{font-family: ui-monospace, monospace; font-size: .85rem; color: {MUTED}; white-space: nowrap;}}
.snippet {{font-size: .9rem; line-height: 1.55; color: #5b4152;}}
.terms {{display: flex; flex-wrap: wrap; gap: .35rem; margin: .3rem 0 .9rem 0;}}
.term {{background: #f5f3ff; color: {VIOLET}; border: 1px solid #ddd6fe; border-radius: 8px;
        padding: .1rem .5rem; font-family: ui-monospace, monospace; font-size: .8rem;}}
.panel {{background: #fff; border: 1px solid {LINE}; border-radius: 18px; padding: 1rem 1.1rem;}}
.panel .lbl {{font-size: .78rem; color: {MUTED}; font-weight: 500;}}
.empty {{text-align: center; padding: 2.4rem 1rem; color: {MUTED}; background: rgba(255,255,255,.7);
         border: 1px dashed #f0b8d3; border-radius: 18px;}}
.model-head {{display: flex; align-items: center; gap: .6rem; margin-bottom: .3rem;}}
</style>
""",
    unsafe_allow_html=True,
)


def section(title: str, hint: str = "") -> None:
    hint_html = f'<span class="hint">{html.escape(hint)}</span>' if hint else ""
    st.markdown(f'<div class="section"><span class="bar"></span><span class="txt">{html.escape(title)}</span>'
                f'{hint_html}</div>', unsafe_allow_html=True)


def kpis(items, small: bool = False) -> None:
    """Cartes de chiffres clés : items = [(libellé, valeur, sous-titre), ...]."""
    cards = "".join(
        f'<div class="kpi"><div class="l">{html.escape(l)}</div><div class="v">{html.escape(v)}</div>'
        + (f'<div class="s">{html.escape(sub)}</div>' if sub else "") + "</div>"
        for l, v, sub in items
    )
    st.markdown(f'<div class="kpis{" small" if small else ""}">{cards}</div>', unsafe_allow_html=True)


def fam_pill(name: str) -> str:
    fam = family(name)
    return f'<span class="fam-pill" style="background:{FAMILY_COLORS[fam]}">{fam}</span>'


def bar_chart(series: pd.Series, title: str):
    """Barres horizontales triées, colorées par famille de modèle, valeur affichée."""
    df = series.rename("value").reset_index()
    df.columns = ["key", "value"]
    df["Modèle"] = df["key"].map(label)
    df["Famille"] = df["key"].map(family)
    order = df.sort_values("value", ascending=False)["Modèle"].tolist()
    fams = [f for f in FAMILY_COLORS if f in set(df["Famille"])]
    base = alt.Chart(df).encode(
        y=alt.Y("Modèle:N", sort=order, title=None, axis=alt.Axis(labelLimit=280, labelOverlap=False)),
        x=alt.X("value:Q", title=title, scale=alt.Scale(domain=[0, max(1e-9, df["value"].max() * 1.12)])),
        tooltip=["Modèle", "Famille", alt.Tooltip("value:Q", title=title, format=".4f")],
    )
    bars = base.mark_bar(cornerRadiusEnd=6, height=18).encode(
        color=alt.Color("Famille:N", scale=alt.Scale(domain=fams, range=[FAMILY_COLORS[f] for f in fams]),
                        legend=alt.Legend(orient="bottom", title=None)))
    text = base.mark_text(align="left", dx=5, fontSize=11, color=INK).encode(text=alt.Text("value:Q", format=".3f"))
    chart = (bars + text).properties(height=max(240, 34 * len(df)))
    return style_chart(chart)


def curve_chart(df: pd.DataFrame, x: str, y: str, title_x: str, title_y: str, step: bool = False):
    """Courbes P–R (une couleur par modèle)."""
    names = list(dict.fromkeys(df["Modèle"]))
    line = alt.Chart(df).mark_line(strokeWidth=2.4, interpolate="step-after" if step else "linear").encode(
        x=alt.X(f"{x}:Q", title=title_x, scale=alt.Scale(domain=[0, 1])),
        y=alt.Y(f"{y}:Q", title=title_y, scale=alt.Scale(domain=[0, 1.02])),
        color=alt.Color("Modèle:N", scale=alt.Scale(domain=names, range=PALETTE[: len(names)]),
                        legend=alt.Legend(orient="bottom", title=None, columns=2, labelLimit=300)),
        tooltip=["Modèle", alt.Tooltip(f"{x}:Q", title=title_x, format=".2f"),
                 alt.Tooltip(f"{y}:Q", title=title_y, format=".3f")],
    )
    chart = line if step else line + line.mark_circle(size=38)
    return style_chart(chart.properties(height=380).interactive())


def style_chart(chart):
    return chart.configure_view(strokeWidth=0).configure_axis(
        gridColor="#f6e4ee", domainColor="#ead0de", labelColor=MUTED, titleColor=INK,
        labelFont="Poppins", titleFont="Poppins", titleFontWeight=500,
    ).configure_legend(labelColor=INK, labelFont="Poppins").configure(background="#ffffff", padding=14)


def metric_table(df: pd.DataFrame):
    return (df.style.format("{:.4f}")
            .highlight_max(axis=0, props="background-color:#fbcfe8; color:#831843; font-weight:600;"))


@st.cache_data(show_spinner=False)
def read_ranking(path: str):
    """Classement sauvegardé par `main.py evaluate` : qid -> [doc_id, ...] (ordre des rangs)."""
    p = Path(path)
    if not p.exists():
        return None
    df = pd.read_csv(p, sep="\t", header=None, names=["qid", "doc", "rank", "score"])
    df = df.sort_values(["qid", "rank"])
    return {int(q): g["doc"].astype(int).tolist() for q, g in df.groupby("qid")}


# --- chargement (mis en cache) -------------------------------------------------
def make_paths():
    for attempt in (lambda: Paths(), lambda: Paths(ROOT), lambda: Paths(root=ROOT)):
        try:
            return attempt()
        except TypeError:
            continue
    raise RuntimeError("Impossible de créer Paths : envoie-moi config.py pour adapter cette fonction.")


@st.cache_resource(show_spinner="Chargement de la collection MED…")
def load_data():
    paths = make_paths()
    preprocessing.ensure_nltk_resources()
    documents = loader.load_documents(paths.documents_dir)
    doc_terms = preprocessing.preprocess(documents)
    raw_queries = queries.load_queries(paths.med_qry)
    query_terms = preprocessing.preprocess(raw_queries)
    relevance = queries.load_relevance(paths.med_rel)
    return paths, documents, doc_terms, raw_queries, query_terms, relevance


@st.cache_resource(show_spinner="Construction du modèle…")
def get_model(name: str):
    _, _, doc_terms, _, _, relevance = load_data()
    return MODEL_FACTORIES[name](doc_terms, relevance)


def label(name: str) -> str:
    return LABELS.get(name, name)


def read_csv(path):
    path = Path(path)
    return pd.read_csv(path) if path.exists() else None


# --- données -----------------------------------------------------------------------
try:
    paths, documents, doc_terms, raw_queries, query_terms, relevance = load_data()
except Exception as exc:  # documents/ absent, config différente, etc.
    st.error(f"Impossible de charger la collection : {exc}")
    st.info("Dans le terminal, sur Les_modeles, lance d'abord : python main.py all")
    st.stop()

summary = read_csv(paths.summary_file)
if summary is not None:
    summary = summary.set_index("model")

# --- en-tête -------------------------------------------------------------------------
best_chip = ""
if summary is not None and "AP" in summary:
    best_chip = (f'<div class="chip"><div class="v">{summary["AP"].max():.3f}</div>'
                 f'<div class="l">Meilleure MAP · {html.escape(label(summary["AP"].idxmax()))}</div></div>')
st.markdown(
    f"""<div class="hero">
<p class="kicker">M2 SII · USTHB · Recherche d'Information</p>
<p class="title">Moteur de Recherche d'Information</p>
<p class="sub">Collection MEDLINE : recherche, comparaison et évaluation des modèles de RI.</p>
<div class="chips">
  <div class="chip"><div class="v">{len(documents)}</div><div class="l">documents</div></div>
  <div class="chip"><div class="v">{len(raw_queries)}</div><div class="l">requêtes MED.QRY</div></div>
  <div class="chip"><div class="v">{len(MODEL_FACTORIES)}</div><div class="l">modèles</div></div>
  {best_chip}
</div></div>""",
    unsafe_allow_html=True,
)

# --- barre latérale ------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """<div class="brand"><div class="logo">RI</div>
<div><div class="t">IR Platform</div><div class="s">Collection MED</div></div></div>""",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-title">Modèle de recherche</div>', unsafe_allow_html=True)
    model_name = st.selectbox("Modèle", list(MODEL_FACTORIES), format_func=label, label_visibility="collapsed")
    st.markdown(fam_pill(model_name), unsafe_allow_html=True)
    st.markdown('<div class="side-title">Affichage</div>', unsafe_allow_html=True)
    top_k = st.slider("Nombre de résultats", 5, 50, 10, step=5)
    if summary is not None and model_name in summary.index:
        st.markdown('<div class="side-title">Performance moyenne</div>', unsafe_allow_html=True)
        kpis([("MAP", f"{summary.loc[model_name, 'AP']:.3f}", ""),
              ("nDCG@20", f"{summary.loc[model_name, 'nDCG@20']:.3f}", "")], small=True)
    st.markdown(
        '<div class="side-title">À savoir</div><div class="side-note">Les modèles « + pertinence » utilisent '
        "MED.REL : ils ne sont actifs que pour une requête MED, et leurs scores sont optimistes.</div>",
        unsafe_allow_html=True,
    )

tab_search, tab_compare, tab_curves, tab_models, tab_ltr = st.tabs(
    ["Recherche", "Comparaison", "Courbes P–R", "Modèles", "Learning to Rank"]
)

# ==================================================================================
# Recherche
# ==================================================================================
with tab_search:
    mode = st.radio("Type de requête", ["Requête MED", "Requête libre"], horizontal=True)
    qid = None
    if mode == "Requête MED":
        qid = st.selectbox(
            "Requête", list(raw_queries),
            format_func=lambda q: f"Q{q} – {str(raw_queries[q])[:90]}",
        )
        query_text = str(raw_queries[qid])
        terms = query_terms[qid]
        st.text_area("Texte de la requête", query_text, height=90, disabled=True)
    else:
        query_text = st.text_input("Ta requête (en anglais)", placeholder="ex: lung cancer treatment in children")
        terms = preprocessing.preprocess({0: query_text})[0] if query_text.strip() else []

    if not terms:
        st.markdown('<div class="empty">Choisis une requête ou écris-en une pour lancer la recherche.</div>',
                    unsafe_allow_html=True)
    else:
        ranked = get_model(model_name).rank(terms, query_id=qid)
        rel_docs = relevance.get(qid, set()) if qid is not None else set()

        left, right = st.columns([3, 1.15], gap="large")
        with right:
            chips = "".join(f'<span class="term">{html.escape(t)}</span>' for t in terms)
            st.markdown(f'<div class="panel"><div class="lbl">Termes après prétraitement</div>'
                        f'<div class="terms">{chips}</div></div>', unsafe_allow_html=True)
            st.write("")
            if qid is not None:
                try:
                    m = evaluation.evaluate_run(
                        {qid: [d for d, _ in ranked]}, relevance, EVAL_CUTOFFS, DCG_CUTOFF
                    )[qid]
                    kpis([("AP de cette requête", f"{m['AP']:.3f}", ""),
                          ("P@10", f"{m.get('P@10', 0):.3f}", ""),
                          ("nDCG@20", f"{m.get('nDCG@20', 0):.3f}", "")])
                except Exception:
                    pass
                found = sum(1 for d, _ in ranked[:top_k] if d in rel_docs)
                st.caption(f"{len(rel_docs)} documents pertinents dans MED.REL · {found} dans le top {top_k}")
        with left:
            section(f"Top {top_k}", label(model_name))
            top = ranked[:top_k]
            for position, (doc_id, score) in enumerate(top, start=1):
                is_rel = doc_id in rel_docs
                snippet = html.escape(str(documents.get(doc_id, ""))[:320].replace("\n", " "))
                badge = '<span class="badge">pertinent</span>' if is_rel else ""
                st.markdown(
                    f"""<div class="doc-card {'rel' if is_rel else ''}">
<div class="head"><span><span class="rank">#{position}</span><span class="name">Document {doc_id}</span>{badge}</span>
<span class="score">score {score:.4f}</span></div>
<div class="snippet">{snippet}…</div></div>""",
                    unsafe_allow_html=True,
                )

# ==================================================================================
# Comparaison
# ==================================================================================
with tab_compare:
    if summary is None:
        st.markdown('<div class="empty">Les résultats d\'évaluation n\'existent pas encore.</div>',
                    unsafe_allow_html=True)
        st.write("")
        if st.button("Lancer l'évaluation de tous les modèles", type="primary"):
            with st.spinner("Évaluation en cours (quelques minutes, LSI est le plus lent)…"):
                pipeline.run_evaluation(paths)
            st.rerun()
    else:
        best = lambda col: summary[col].idxmax()
        kpis([
            ("Meilleure MAP", f"{summary['AP'].max():.4f}", label(best("AP"))),
            ("Meilleur nDCG@20", f"{summary['nDCG@20'].max():.4f}", label(best("nDCG@20"))),
            ("Meilleur MRR", f"{summary['RR'].max():.4f}", label(best("RR"))),
            ("Meilleure P@10", f"{summary['P@10'].max():.4f}", label(best("P@10"))),
        ])

        section("Toutes les métriques", "moyenne sur les requêtes")
        shown = summary.rename(columns=METRIC_NAMES).rename(index=label)
        shown.index.name = "Modèle"
        st.dataframe(metric_table(shown), use_container_width=True)
        st.caption("En rose : le meilleur modèle pour chaque métrique. "
                   "Les modèles « + pertinence » voient MED.REL : leur score est optimiste.")

        section("Comparaison graphique")
        metric = st.selectbox("Métrique", list(shown.columns),
                              index=list(shown.columns).index("MAP"))
        values = summary.rename(columns=METRIC_NAMES)[metric]
        st.altair_chart(bar_chart(values, metric), use_container_width=True)

        gain = read_csv(paths.gain_file)
        if gain is not None:
            section("Gain (%)", "nDCG@20 par rapport au modèle de référence, requêtes 1 à 10")
            gain_col = [c for c in gain.columns if c.startswith("gain")]
            if gain_col:
                g = gain.set_index("model")[gain_col[0]].astype(float)
                gdf = g.rename("value").reset_index()
                gdf.columns = ["key", "value"]
                gdf["Modèle"] = gdf["key"].map(label)
                gdf["signe"] = gdf["value"].map(lambda v: "gain" if v >= 0 else "perte")
                order = gdf.sort_values("value", ascending=False)["Modèle"].tolist()
                gchart = alt.Chart(gdf).mark_bar(cornerRadius=5, height=18).encode(
                    y=alt.Y("Modèle:N", sort=order, title=None, axis=alt.Axis(labelLimit=280, labelOverlap=False)),
                    x=alt.X("value:Q", title="Gain (%)"),
                    color=alt.Color("signe:N", scale=alt.Scale(domain=["gain", "perte"], range=["#10b981", "#ef4444"]),
                                    legend=None),
                    tooltip=["Modèle", alt.Tooltip("value:Q", title="Gain (%)", format="+.2f")],
                ).properties(height=max(240, 34 * len(gdf)))
                st.altair_chart(style_chart(gchart), use_container_width=True)
            gain["model"] = gain["model"].map(label)
            with st.expander("Tableau du gain"):
                st.dataframe(gain, hide_index=True, use_container_width=True)

        st.write("")
        if st.button("Relancer l'évaluation"):
            with st.spinner("Évaluation en cours…"):
                pipeline.run_evaluation(paths)
            st.rerun()

# ==================================================================================
# Courbes
# ==================================================================================
with tab_curves:
    curve = read_csv(paths.interpolated_curve_file)
    if curve is None:
        st.markdown('<div class="empty">Lance d\'abord l\'évaluation dans l\'onglet Comparaison.</div>',
                    unsafe_allow_html=True)
    else:
        models_avail = list(curve.columns[1:])
        section("Courbe Précision–Rappel interpolée", "11 niveaux de rappel, moyenne sur toutes les requêtes")
        chosen = st.multiselect("Modèles à afficher", models_avail,
                                default=models_avail[:4], format_func=label)
        if chosen:
            data = curve.melt(id_vars="recall", value_vars=chosen, var_name="key", value_name="precision")
            data["Modèle"] = data["key"].map(label)
            st.altair_chart(curve_chart(data, "recall", "precision", "Rappel", "Précision interpolée"),
                            use_container_width=True)

        section("Courbes d'une requête précise", "calculées à partir des classements de main.py evaluate")
        cq1, cq2 = st.columns([1, 2])
        with cq1:
            judged = [q for q in raw_queries if relevance.get(q)]
            pr_qid = st.selectbox("Requête", judged, format_func=lambda q: f"Q{q} – {str(raw_queries[q])[:45]}",
                                  key="pr_qid")
        with cq2:
            pr_models = st.multiselect("Modèles", models_avail, default=chosen or models_avail[:4],
                                       format_func=label, key="pr_models")
        raw_rows, interp_rows = [], []
        for name in pr_models:
            ranking = read_ranking(str(paths.ranking_file(name)))
            if not ranking or pr_qid not in ranking:
                continue
            rel = relevance[pr_qid]
            for r, p in evaluation.precision_recall_points(ranking[pr_qid], rel):
                raw_rows.append({"Modèle": label(name), "recall": r, "precision": p})
            for r, p in zip(evaluation.RECALL_LEVELS, evaluation.interpolated_precision(ranking[pr_qid], rel)):
                interp_rows.append({"Modèle": label(name), "recall": r, "precision": p})
        if raw_rows:
            g1, g2 = st.columns(2, gap="medium")
            with g1:
                st.markdown(f"**Précision–Rappel · Q{pr_qid}**")
                st.altair_chart(curve_chart(pd.DataFrame(raw_rows), "recall", "precision",
                                            "Rappel", "Précision", step=True), use_container_width=True)
            with g2:
                st.markdown(f"**Précision–Rappel interpolée · Q{pr_qid}**")
                st.altair_chart(curve_chart(pd.DataFrame(interp_rows), "recall", "precision",
                                            "Rappel", "Précision interpolée"), use_container_width=True)
        else:
            image_path = Path(paths.evaluation_dir) / "pr_curve_query_1.png"
            if image_path.exists():
                st.image(str(image_path), caption="Requête 1 (générée par python main.py evaluate --pr-query 1)")
            else:
                st.caption("Aucun classement trouvé dans output/evaluation : lance python main.py evaluate.")

        section("Résultats par requête")
        model_for_table = st.selectbox("Modèle", list(MODEL_FACTORIES), format_func=label, key="pq")
        per_query = read_csv(paths.per_query_file(model_for_table))
        if per_query is not None:
            st.dataframe(per_query, hide_index=True, use_container_width=True, height=320)

# ==================================================================================
# Learning to Rank (bonus)
# ==================================================================================
with tab_ltr:
    ltr_dir = paths.output_dir / "ltr"
    ltr_summary = read_csv(ltr_dir / "summary_ltr.csv")
    section("Résultats Learning to Rank", "validation croisée séparant les requêtes")
    st.caption(
        "Pointwise (régression logistique), Pairwise (RankSVM) et Listwise (LambdaMART), "
        "évalués par validation croisée séparant les requêtes."
    )

    if ltr_summary is None:
        st.markdown('<div class="empty">Les résultats LTR n\'existent pas encore.</div>', unsafe_allow_html=True)
        st.write("")
        if st.button("Lancer l'évaluation Learning to Rank", type="primary"):
            with st.spinner("Entraînement et validation croisée des modèles LTR…"):
                from ir_search.ranking_models.experiment import run_ltr

                run_ltr(paths)
            st.rerun()
    else:
        # The LTR summary also contains its baseline feature models. Keep only
        # the three learned rankers here to avoid duplicate baseline rows.
        learned = ltr_summary[ltr_summary["model"].str.startswith("ltr_")]
        if len(learned):
            kpis([(label(row["model"]), f"MAP {row['AP']:.4f}", f"nDCG@20 {row['nDCG@20']:.4f}")
                  for _, row in learned.iterrows()])
        base_summary = read_csv(paths.summary_file)
        if base_summary is not None:
            comparison = pd.concat([base_summary, learned], ignore_index=True)
            raw = comparison.set_index("model").rename(columns=METRIC_NAMES)
            shown = raw.rename(index=label)
            shown.index.name = "Modèle"
            section("Comparaison avec les modèles de recherche")
            st.dataframe(metric_table(shown), use_container_width=True)
            metric = st.selectbox(
                "Métrique à comparer", list(shown.columns),
                index=list(shown.columns).index("MAP"), key="ltr_metric",
            )
            st.altair_chart(bar_chart(raw[metric], metric), use_container_width=True)
        else:
            st.dataframe(
                learned.set_index("model").rename(columns=METRIC_NAMES).rename(index=label)
                .style.format("{:.4f}"),
                use_container_width=True,
            )

        ltr_curve = ltr_dir / "pr_curve_ltr.png"
        if ltr_curve.exists():
            section("Courbe Précision–Rappel interpolée")
            st.image(str(ltr_curve), caption="Modèles de référence et modèles Learning to Rank")

        section("Métriques par requête")
        ltr_model = st.selectbox(
            "Modèle Learning to Rank", list(learned["model"]),
            format_func=label, key="ltr_per_query_model",
        )
        per_query_ltr = read_csv(ltr_dir / f"per_query_{ltr_model}.csv")
        if per_query_ltr is not None:
            st.dataframe(per_query_ltr, hide_index=True, use_container_width=True, height=320)

# ==================================================================================
# Modèles
# ==================================================================================
with tab_models:
    section("Les modèles de la plateforme", "formule et performance de chacun")
    for name in MODEL_FACTORIES:
        with st.expander(f"{label(name)}  ·  {family(name)}", expanded=(name == model_name)):
            st.markdown(f'<div class="model-head">{fam_pill(name)}</div>', unsafe_allow_html=True)
            if name in FORMULAS:
                latex, note = FORMULAS[name]
                st.latex(latex)
                st.write(note)
            else:
                st.write("Pas de description pour ce modèle.")
            if summary is not None and name in summary.index:
                kpis([("MAP", f"{summary.loc[name, 'AP']:.4f}", ""),
                      ("nDCG@20", f"{summary.loc[name, 'nDCG@20']:.4f}", ""),
                      ("MRR", f"{summary.loc[name, 'RR']:.4f}", "")])
