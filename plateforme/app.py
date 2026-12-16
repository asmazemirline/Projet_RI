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

# --- style --------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, .stApp, [class*="css"] {font-family: 'Poppins', sans-serif;}
.stApp {background: linear-gradient(160deg, #fff5f9 0%, #fde7f1 45%, #f3e8ff 100%);}
.stApp, .stApp p, .stApp label, .stApp span, .stApp li, .stMarkdown, h1, h2, h3, h4, h5 {color: #4a1d3d;}
[data-testid="stSidebar"] {background: linear-gradient(180deg, #ffe4ef 0%, #f5e1ff 100%);}
[data-testid="stSidebar"] * {color: #4a1d3d;}
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {background: linear-gradient(120deg, #f472b6 0%, #ec4899 45%, #a78bfa 100%);
       padding: 1.8rem 2.2rem; border-radius: 24px; margin-bottom: 1.4rem;
       box-shadow: 0 10px 30px rgba(236, 72, 153, .25);}
.hero h1, .hero p {color: #ffffff !important;}
.hero h1 {margin: 0; font-size: 2rem; font-weight: 700;}
.hero p {margin: .3rem 0 0 0; opacity: .95;}
.stTabs [data-baseweb="tab-list"] {gap: .4rem;}
.stTabs [data-baseweb="tab"] {background: rgba(255,255,255,.65); border-radius: 999px; padding: .4rem 1.1rem;}
.stTabs [aria-selected="true"] {background: #ec4899 !important;}
.stTabs [aria-selected="true"] p {color: #ffffff !important;}
.stTabs [data-baseweb="tab-highlight"] {display: none;}
[data-testid="stMetric"] {background: rgba(255,255,255,.8); border-radius: 18px; padding: .9rem 1.2rem;
       box-shadow: 0 4px 14px rgba(236, 72, 153, .12);}
.stButton > button {background: #ec4899; color: #fff; border: none; border-radius: 999px; padding: .5rem 1.4rem;}
.stButton > button:hover {background: #db2777; color: #fff;}
.doc-card {border: 1px solid #f9c6dd; border-radius: 18px; padding: .95rem 1.2rem; margin-bottom: .8rem;
           background: rgba(255,255,255,.85); box-shadow: 0 4px 14px rgba(236, 72, 153, .08);}
.doc-card.rel {border-left: 7px solid #ec4899; background: #fff0f7;}
.doc-card .head {display: flex; justify-content: space-between; align-items: center; font-weight: 600;}
.rank {background: #a78bfa; color: #fff; border-radius: 999px; padding: .05rem .7rem; margin-right: .6rem; font-size: .85rem;}
.badge {background: #ec4899; color: #fff; border-radius: 999px; padding: .08rem .65rem; font-size: .75rem; margin-left: .6rem;}
.score {font-family: monospace; opacity: .75; font-size: .9rem;}
.snippet {margin-top: .4rem; font-size: .92rem; opacity: .85;}
</style>
""",
    unsafe_allow_html=True,
)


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

# --- en-tête -------------------------------------------------------------------------
st.markdown(
    f"""<div class="hero"><h1>Moteur de Recherche d'Information</h1>
<p>Collection MED · {len(documents)} documents · {len(raw_queries)} requêtes · {len(MODEL_FACTORIES)} modèles</p></div>""",
    unsafe_allow_html=True,
)

# --- barre latérale ------------------------------------------------------------------
with st.sidebar:
    st.header("Paramètres")
    model_name = st.selectbox("Modèle", list(MODEL_FACTORIES), format_func=label)
    top_k = st.slider("Nombre de résultats", 5, 50, 10, step=5)
    st.caption("Les modèles « + pertinence » utilisent MED.REL : ils ne sont actifs que pour une requête MED.")

tab_search, tab_compare, tab_curves, tab_models, tab_ltr, tab_graphs = st.tabs(
    ["Recherche", "Comparaison", "Courbes P–R", "Modèles", "Learning to Rank", "Graphiques"]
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
        st.text_area("Texte de la requête", query_text, height=110, disabled=True)
    else:
        query_text = st.text_input("Ta requête (en anglais)", placeholder="ex: lung cancer treatment in children")
        terms = preprocessing.preprocess({0: query_text})[0] if query_text.strip() else []

    if not terms:
        st.info("Choisis une requête ou écris-en une pour lancer la recherche.")
    else:
        ranked = get_model(model_name).rank(terms, query_id=qid)
        rel_docs = relevance.get(qid, set()) if qid is not None else set()

        left, right = st.columns([3, 1])
        with right:
            st.markdown("**Termes après prétraitement**")
            st.code(" ".join(terms), language=None)
            if qid is not None:
                try:
                    m = evaluation.evaluate_run(
                        {qid: [d for d, _ in ranked]}, relevance, EVAL_CUTOFFS, DCG_CUTOFF
                    )[qid]
                    st.metric("AP de cette requête", f"{m['AP']:.3f}")
                    st.metric("P@10", f"{m.get('P@10', 0):.3f}")
                    st.metric("nDCG@20", f"{m.get('nDCG@20', 0):.3f}")
                except Exception:
                    pass
                st.caption(f"{len(rel_docs)} documents pertinents dans MED.REL")
        with left:
            st.markdown(f"**Top {top_k}** avec *{label(model_name)}*")
            for position, (doc_id, score) in enumerate(ranked[:top_k], start=1):
                is_rel = doc_id in rel_docs
                snippet = html.escape(str(documents.get(doc_id, ""))[:320].replace("\n", " "))
                badge = '<span class="badge">pertinent</span>' if is_rel else ""
                st.markdown(
                    f"""<div class="doc-card {'rel' if is_rel else ''}">
<div class="head"><span><span class="rank">#{position}</span>Document {doc_id}{badge}</span>
<span class="score">score {score:.4f}</span></div>
<div class="snippet">{snippet}…</div></div>""",
                    unsafe_allow_html=True,
                )

# ==================================================================================
# Comparaison
# ==================================================================================
summary = read_csv(paths.summary_file)

with tab_compare:
    if summary is None:
        st.info("Les résultats d'évaluation n'existent pas encore.")
        if st.button("Lancer l'évaluation de tous les modèles", type="primary"):
            with st.spinner("Évaluation en cours (quelques minutes, LSI est le plus lent)…"):
                pipeline.run_evaluation(paths)
            st.rerun()
    else:
        summary = summary.set_index("model")
        best = lambda col: summary[col].idxmax()
        c1, c2, c3 = st.columns(3)
        c1.metric("Meilleure MAP", f"{summary['AP'].max():.4f}", label(best("AP")))
        c2.metric("Meilleur nDCG@20", f"{summary['nDCG@20'].max():.4f}", label(best("nDCG@20")))
        c3.metric("Meilleur MRR", f"{summary['RR'].max():.4f}", label(best("RR")))

        st.markdown("##### Toutes les métriques (moyenne sur les requêtes)")
        shown = summary.rename(columns=METRIC_NAMES).rename(index=label)
        st.dataframe(shown.style.format("{:.4f}").highlight_max(axis=0, color="#fbcfe8"),
                     use_container_width=True)
        st.caption("En rose : le meilleur modèle pour chaque métrique. "
                   "Les modèles « + pertinence » voient MED.REL : leur score est optimiste.")

        st.markdown("##### Comparaison graphique")
        metric = st.selectbox("Métrique", list(shown.columns),
                              index=list(shown.columns).index("MAP"))
        st.bar_chart(shown[metric].sort_values(ascending=False))

        gain = read_csv(paths.gain_file)
        if gain is not None:
            st.markdown("##### Gain (%) de nDCG@20 par rapport au modèle de référence (requêtes 1 à 10)")
            gain["model"] = gain["model"].map(label)
            st.dataframe(gain, hide_index=True, use_container_width=True)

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
        st.info("Lance d'abord l'évaluation dans l'onglet Comparaison.")
    else:
        st.markdown("##### Courbe Précision–Rappel interpolée (11 niveaux, moyenne sur les requêtes)")
        chosen = st.multiselect("Modèles à afficher", list(curve.columns[1:]),
                                default=list(curve.columns[1:])[:4], format_func=label)
        if chosen:
            data = curve.set_index("recall")[chosen].rename(columns=label)
            st.line_chart(data)
            st.caption("Axe horizontal : rappel · axe vertical : précision interpolée.")

        st.markdown("##### Courbe d'une requête précise")
        image_path = Path(paths.evaluation_dir) / "pr_curve_query_1.png"
        if image_path.exists():
            st.image(str(image_path), caption="Requête 1 (générée par python main.py evaluate --pr-query 1)")
        else:
            st.caption("Aucune image trouvée dans output/evaluation.")

        st.markdown("##### Résultats par requête")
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
    st.markdown("##### Résultats Learning to Rank")
    st.caption(
        "Pointwise (régression logistique), Pairwise (RankSVM) et Listwise (LambdaMART), "
        "évalués par validation croisée séparant les requêtes."
    )

    if ltr_summary is None:
        st.info("Les résultats LTR n'existent pas encore.")
        if st.button("Lancer l'évaluation Learning to Rank", type="primary"):
            with st.spinner("Entraînement et validation croisée des modèles LTR…"):
                from ir_search.ranking_models.experiment import run_ltr

                run_ltr(paths)
            st.rerun()
    else:
        # The LTR summary also contains its baseline feature models. Keep only
        # the three learned rankers here to avoid duplicate baseline rows.
        learned = ltr_summary[ltr_summary["model"].str.startswith("ltr_")]
        base_summary = read_csv(paths.summary_file)
        if base_summary is not None:
            comparison = pd.concat([base_summary, learned], ignore_index=True)
            shown = comparison.set_index("model").rename(columns=METRIC_NAMES).rename(index=label)
            st.markdown("##### Comparaison avec les modèles de recherche")
            st.dataframe(
                shown.style.format("{:.4f}").highlight_max(axis=0, color="#fbcfe8"),
                use_container_width=True,
            )
            metric = st.selectbox(
                "Métrique à comparer", list(shown.columns),
                index=list(shown.columns).index("MAP"), key="ltr_metric",
            )
            st.bar_chart(shown[metric].sort_values(ascending=False))
        else:
            st.dataframe(
                learned.set_index("model").rename(columns=METRIC_NAMES).rename(index=label)
                .style.format("{:.4f}"),
                use_container_width=True,
            )

        ltr_curve = ltr_dir / "pr_curve_ltr.png"
        if ltr_curve.exists():
            st.markdown("##### Courbe Précision–Rappel interpolée")
            st.image(str(ltr_curve), caption="Modèles de référence et modèles Learning to Rank")

        st.markdown("##### Métriques par requête")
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
    st.markdown("Chaque modèle de la plateforme, avec sa formule.")
    for name in MODEL_FACTORIES:
        with st.expander(label(name), expanded=(name == model_name)):
            if name in FORMULAS:
                latex, note = FORMULAS[name]
                st.latex(latex)
                st.write(note)
            else:
                st.write("Pas de description pour ce modèle.")
            if summary is not None and name in summary.index:
                st.caption(f"MAP = {summary.loc[name, 'AP']:.4f} · nDCG@20 = {summary.loc[name, 'nDCG@20']:.4f}")

# ==================================================================================
# Graphiques (à coller tout à la fin de plateforme/app.py)
# ==================================================================================
with tab_graphs:
    PALETTE = ["#ec4899", "#7c3aed", "#0ea5e9", "#10b981", "#f59e0b",
               "#ef4444", "#6366f1", "#14b8a6", "#a16207", "#64748b", "#be185d", "#0369a1"]

    def color_scale(model_labels):
        return alt.Scale(domain=list(model_labels), range=PALETTE[: len(model_labels)])

    sm = read_csv(paths.summary_file)
    if sm is None:
        st.info("Lance d'abord l'évaluation dans l'onglet Comparaison.")
    else:
        sm = sm.set_index("model")
        names = [label(m) for m in sm.index]
        scale = color_scale(names)

        # Résultats par requête de tous les modèles évalués (pour les graphiques 3 à 5)
        frames = []
        for m in sm.index:
            pq = read_csv(paths.per_query_file(m))
            if pq is None or "AP" not in pq.columns:
                continue
            pq = pq[pq["query"].astype(str) != "MEAN"]
            frames.append(pd.DataFrame({
                "Requête": pq["query"].astype(int),
                "Modèle": label(m),
                "AP": pq["AP"].astype(float),
            }))
        all_pq = pd.concat(frames, ignore_index=True) if frames else None

        # 1. Barres groupées -----------------------------------------------------
        st.markdown("##### 1. Plusieurs métriques côte à côte")
        wanted = [c for c in ["AP", "P@10", "R@20", "nDCG@20", "RR"] if c in sm.columns]
        chosen_metrics = st.multiselect(
            "Métriques", wanted, default=wanted,
            format_func=lambda c: METRIC_NAMES.get(c, c), key="g_metrics",
        )
        if chosen_metrics:
            long = (sm[chosen_metrics].rename(columns=METRIC_NAMES).rename(index=label)
                    .reset_index().melt("model", var_name="Métrique", value_name="Valeur"))
            st.altair_chart(
                alt.Chart(long).mark_bar().encode(
                    x=alt.X("Métrique:N", title=None),
                    xOffset="model:N",
                    y=alt.Y("Valeur:Q", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("model:N", scale=scale, title="Modèle"),
                    tooltip=["model", "Métrique", alt.Tooltip("Valeur:Q", format=".4f")],
                ).properties(height=360),
                use_container_width=True,
            )

        # 2. Précision ou rappel selon k -----------------------------------------
        st.markdown("##### 2. Précision ou rappel selon le nombre de documents lus (k)")
        pref = st.radio("Mesure", ["P", "R"], horizontal=True, key="g_pref",
                        format_func=lambda p: "Précision@k" if p == "P" else "Rappel@k")
        ks = sorted({int(c.split("@")[1]) for c in sm.columns if c.startswith(f"{pref}@")})
        if ks:
            at_k = pd.DataFrame([
                {"model": label(m), "k": k, "Valeur": sm.loc[m, f"{pref}@{k}"]}
                for m in sm.index for k in ks
            ])
            st.altair_chart(
                alt.Chart(at_k).mark_line(point=True, strokeWidth=2.5).encode(
                    x=alt.X("k:O", title="k"),
                    y=alt.Y("Valeur:Q", title="Précision" if pref == "P" else "Rappel"),
                    color=alt.Color("model:N", scale=scale, title="Modèle"),
                    tooltip=["model", "k", alt.Tooltip("Valeur:Q", format=".4f")],
                ).properties(height=340),
                use_container_width=True,
            )
            st.caption("La précision baisse quand k augmente, le rappel monte : c'est le même compromis que sur la courbe P–R.")

        if all_pq is not None:
            # 3. Carte de chaleur ------------------------------------------------
            st.markdown("##### 3. AP de chaque modèle sur chaque requête")
            st.altair_chart(
                alt.Chart(all_pq).mark_rect().encode(
                    x=alt.X("Modèle:N", axis=alt.Axis(labelAngle=-40)),
                    y=alt.Y("Requête:O"),
                    color=alt.Color("AP:Q", scale=alt.Scale(scheme="redpurple", domain=[0, 1])),
                    tooltip=["Modèle", "Requête", alt.Tooltip("AP:Q", format=".3f")],
                ).properties(height=560),
                use_container_width=True,
            )
            st.caption("Une ligne claire = requête difficile pour tous les modèles ; une colonne foncée = modèle régulier.")

            # 4. Boîtes à moustaches --------------------------------------------
            st.markdown("##### 4. Régularité des modèles (distribution de l'AP sur les requêtes)")
            st.altair_chart(
                alt.Chart(all_pq).mark_boxplot(extent="min-max", size=28).encode(
                    x=alt.X("Modèle:N", axis=alt.Axis(labelAngle=-40)),
                    y=alt.Y("AP:Q", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("Modèle:N", scale=scale, legend=None),
                ).properties(height=360),
                use_container_width=True,
            )
            st.caption("Une boîte haute et étroite = bon et régulier ; une boîte large = résultats très variables selon la requête.")

            # 5. Duel entre deux modèles ----------------------------------------
            st.markdown("##### 5. Duel : deux modèles requête par requête")
            available = sorted(all_pq["Modèle"].unique())
            if len(available) >= 2:
                c1, c2 = st.columns(2)
                a = c1.selectbox("Modèle A (axe horizontal)", available, index=0, key="duel_a")
                b = c2.selectbox("Modèle B (axe vertical)", available, index=1, key="duel_b")
                if a == b:
                    st.info("Choisis deux modèles différents.")
                else:
                    piv = all_pq.pivot(index="Requête", columns="Modèle", values="AP")
                    duel = piv[[a, b]].rename(columns={a: "A", b: "B"}).reset_index()
                    points = alt.Chart(duel).mark_circle(size=90, color="#ec4899", opacity=.85).encode(
                        x=alt.X("A:Q", title=a, scale=alt.Scale(domain=[0, 1])),
                        y=alt.Y("B:Q", title=b, scale=alt.Scale(domain=[0, 1])),
                        tooltip=["Requête", alt.Tooltip("A:Q", format=".3f"), alt.Tooltip("B:Q", format=".3f")],
                    )
                    diagonal = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
                        strokeDash=[5, 5], color="#9ca3af").encode(x="x:Q", y="y:Q")
                    st.altair_chart((diagonal + points).properties(height=420), use_container_width=True)
                    wins_b = int((duel["B"] > duel["A"]).sum())
                    wins_a = int((duel["A"] > duel["B"]).sum())
                    st.caption(
                        f"Au-dessus de la diagonale, B fait mieux : B gagne sur {wins_b} requêtes, "
                        f"A sur {wins_a}, égalité sur {len(duel) - wins_a - wins_b}."
                    )

        # 6. Gain ---------------------------------------------------------------
        gain_df = read_csv(paths.gain_file)
        if gain_df is not None:
            gain_col = next((c for c in gain_df.columns if c.startswith("gain_vs")), None)
            if gain_col:
                st.markdown("##### 6. Gain de nDCG@20 par rapport au modèle de référence (requêtes 1 à 10)")
                gain_df = gain_df.assign(Modèle=gain_df["model"].map(label), Gain=gain_df[gain_col].astype(float))
                st.altair_chart(
                    alt.Chart(gain_df).mark_bar().encode(
                        y=alt.Y("Modèle:N", sort="-x", title=None),
                        x=alt.X("Gain:Q", title="Gain (%)"),
                        color=alt.condition(alt.datum.Gain >= 0, alt.value("#ec4899"), alt.value("#94a3b8")),
                        tooltip=["Modèle", alt.Tooltip("Gain:Q", format="+.2f")],
                    ).properties(height=320),
                    use_container_width=True,
                )
                st.caption("Rose = mieux que la référence, gris = moins bien.")
