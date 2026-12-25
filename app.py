"""Application Streamlit : reconnaissance du type de véhicule (DCT + SVM).

Lancement :
    python scripts/run_application.py        # ou : streamlit run app.py

L'application ne contient aucune logique de traitement d'image : elle appelle
`src.application` (lecture, recadrage, prédiction) qui s'appuie sur le
pipeline enregistré et le module `src.models.model_predictor`.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.application import (  # noqa: E402
    CLASS_LABELS,
    HESITATION_MARGIN,
    ImageInputError,
    classify_image,
    draw_roi,
    get_predictor,
    model_view,
    read_image,
    roi_from_fractions,
    scores_table,
)
from src.application.video_processor import (  # noqa: E402
    VideoInputError,
    box_from_fractions,
    build_demo_video,
    classify_video,
    read_frame,
    video_info,
    write_annotated_video,
)
from src.utils import PREDICTIONS_DIR, RAW_DATASET_DIR, load_config  # noqa: E402

CONFIG = load_config()


@st.cache_resource(show_spinner="Chargement du modèle…")
def load_model(path: str):
    return get_predictor(path)


@st.cache_data
def test_examples() -> pd.DataFrame:
    """Quelques images de l'ensemble de test (si les images brutes sont présentes), pour la démonstration."""
    csv = PREDICTIONS_DIR / "predictions_test.csv"
    if not csv.is_file() or not RAW_DATASET_DIR.is_dir():
        return pd.DataFrame(columns=["path", "vraie", "predite", "correct"])
    df = pd.read_csv(csv)
    df = df[df["path"].map(lambda p: (RAW_DATASET_DIR / p).is_file())]
    ok = df[df["correct"]].groupby("vraie", group_keys=False).head(2)
    ko = df[~df["correct"]].groupby("vraie", group_keys=False).head(1)
    return pd.concat([ok, ko]).sort_values(["vraie", "correct"], ascending=[True, False]).reset_index(drop=True)


# ----------------------------------------------------------------------
# Barre latérale : le modèle
# ----------------------------------------------------------------------
def render_sidebar(predictor) -> None:
    info = predictor.info
    st.sidebar.header("Modèle")
    cfg = info.get("pipeline", {})
    if cfg:
        st.sidebar.markdown(
            f"- DCT **{cfg.get('dct_method')}**, {cfg.get('n_coeffs')} coefficients (zigzag)\n"
            f"- Standardisation : {'oui' if cfg.get('standardize') else 'non'}\n"
            f"- SVM **{cfg.get('kernel')}**, C = {cfg.get('C')}, γ = {cfg.get('gamma')}"
        )
    res = info.get("resultats", {})
    if "test_accuracy" in res:
        low, high = res.get("test_accuracy_ic95", [None, None])
        st.sidebar.metric("Précision sur test", f"{100 * res['test_accuracy']:.1f} %",
                          help=f"720 images de test, IC 95 % : {100 * low:.1f} – {100 * high:.1f} %" if low else None)
    if info.get("statut"):
        st.sidebar.caption(f"Statut : {info['statut']}")
    st.sidebar.caption("Classes : " + ", ".join(predictor.class_names))


# ----------------------------------------------------------------------
# Onglet image
# ----------------------------------------------------------------------
def choose_image():
    """Image téléversée ou exemple du jeu de test ; renvoie (image PIL, légende, vraie classe éventuelle)."""
    source = st.radio("Source de l'image", ["Téléverser une image", "Exemple du jeu de test", "Photo (webcam)"],
                      horizontal=True)
    if source == "Photo (webcam)":
        shot = st.camera_input("Photographier le véhicule")
        if shot is None:
            st.info("Autorisez l'accès à la caméra puis prenez une photo du véhicule.")
            return None, None, None
        return read_image(shot, max_bytes=CONFIG.max_upload_bytes, filename="webcam.jpg"), "photo webcam", None
    if source == "Téléverser une image":
        uploaded = st.file_uploader("Image contenant un seul véhicule",
                                    type=[e.lstrip(".") for e in CONFIG.image_extensions],
                                    help=f"Formats : {', '.join(CONFIG.image_extensions)} ; {CONFIG.max_upload_mb:g} Mo au plus.")
        if uploaded is None:
            st.info("Téléversez une image, ou choisissez un exemple du jeu de test.")
            return None, None, None
        return read_image(uploaded, max_bytes=CONFIG.max_upload_bytes, filename=uploaded.name), uploaded.name, None

    examples = test_examples()
    if examples.empty:
        st.warning("Exemples indisponibles : les images brutes (data/raw/Dataset_Vehicles/) sont absentes.")
        return None, None, None
    labels = [f"{r.path}  —  vraie classe : {r.vraie}" + ("" if r.correct else "  (erreur du modèle)")
              for r in examples.itertuples()]
    i = st.selectbox("Exemple", range(len(labels)), format_func=lambda k: labels[k])
    row = examples.iloc[i]
    return read_image(RAW_DATASET_DIR / row["path"]), row["path"], row["vraie"]


def render_image_tab(predictor) -> None:
    st.subheader("Classer une image")
    st.caption("Le modèle attend un véhicule seul, recadré, vu comme dans le dataset (caméra de surveillance en plongée).")
    try:
        image, caption, true_class = choose_image()
    except ImageInputError as e:
        st.error(str(e))
        return
    if image is None:
        return

    roi = None
    if st.checkbox("Recadrer sur le véhicule (zone d'intérêt)", help="À utiliser si l'image contient autre chose que le véhicule."):
        c1, c2 = st.columns(2)
        x0, x1 = c1.slider("Zone horizontale (%)", 0, 100, (0, 100))
        y0, y1 = c2.slider("Zone verticale (%)", 0, 100, (0, 100))
        try:
            roi = roi_from_fractions(image.size, x0 / 100, y0 / 100, x1 / 100, y1 / 100)
        except ImageInputError as e:
            st.error(str(e))
            return

    try:
        result = classify_image(image, predictor, roi=roi, top_k=CONFIG.top_k)
    except Exception as e:  # message clair plutôt qu'une trace d'erreur
        st.error(f"La prédiction a échoué : {e}")
        return

    left, right = st.columns([3, 2])
    with left:
        st.image(draw_roi(image, roi), caption=f"{caption} ({image.size[0]} × {image.size[1]} px)", width="stretch")
    with right:
        st.metric("Classe prédite", result.class_name, help="Indice et nom de data/metadata/class_mapping.json")
        st.markdown(f"**{result.label}**")
        if true_class is not None:
            (st.success if true_class == result.class_name else st.error)(f"Vraie classe : {true_class}")
        if result.hesitant:
            st.warning(
                f"Prédiction hésitante : écart de {result.margin:.2f} entre les deux premières classes "
                f"(seuil {HESITATION_MARGIN:g}). Sur la validation, ces cas sont faux environ 3 fois sur 10."
            )
        top_class = result.ranking[0][0]
        if top_class != result.class_name:
            st.info(f"Le meilleur score est celui de « {top_class} », mais le vote des 15 SVM binaires retient "
                    f"« {result.class_name} » : les deux classes sont à égalité de votes ou presque.")
        st.image(model_view(result), caption="Ce que voit le modèle (64 × 64, niveaux de gris)", width=192)
        st.caption(f"Prétraitement et prédiction : {result.elapsed_ms:.1f} ms")

    st.markdown("**Scores par classe**")
    table = scores_table(result)
    st.bar_chart(table, x="classe", y="score", horizontal=True, sort=False)
    st.dataframe(table, hide_index=True)
    st.caption("Les scores sont ceux du SVM (forme « un contre tous ») : nombre de duels gagnés contre les autres "
               "classes, corrigé de la confiance. Le plus élevé désigne presque toujours la classe prédite ; en cas "
               "d'égalité de votes, les deux peuvent différer. Ce ne sont pas des probabilités.")


# ----------------------------------------------------------------------
# Onglet vidéo (extension facultative)
# ----------------------------------------------------------------------
def _temp_video(name: str, data: bytes) -> str:
    """Écrit la vidéo téléversée dans un fichier temporaire (une fois par fichier)."""
    key = f"video::{name}::{len(data)}"
    if key not in st.session_state:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(name).suffix or ".mp4")
        tmp.write(data)
        tmp.close()
        st.session_state[key] = tmp.name
    return st.session_state[key]


def _demo_video() -> tuple[str, tuple[int, int, int, int], list[str]] | None:
    """Vidéo de démonstration fabriquée à partir d'une image de test par classe."""
    examples = test_examples()
    if examples.empty:
        return None
    if "demo_video" not in st.session_state:
        chosen = examples[examples["correct"]].groupby("vraie").head(1)
        out = Path(tempfile.gettempdir()) / "vtr_demo_video.mp4"
        box = build_demo_video([RAW_DATASET_DIR / p for p in chosen["path"]], out)
        st.session_state["demo_video"] = (str(out), box, list(chosen["vraie"]))
    return st.session_state["demo_video"]


def render_video_tab(predictor) -> None:
    st.subheader("Classer une vidéo dans une zone d'intérêt")
    st.caption("Extension facultative : chaque trame échantillonnée est recadrée sur la zone choisie puis classée. "
               "Il n'y a ni détection ni suivi : le véhicule doit se trouver dans la zone.")
    source = st.radio("Source de la vidéo", ["Téléverser une vidéo", "Vidéo de démonstration"], horizontal=True,
                      key="video_source")
    default_box, expected = None, None
    if source == "Téléverser une vidéo":
        uploaded = st.file_uploader("Vidéo", type=[e.lstrip(".") for e in CONFIG.video_extensions], key="video_file")
        if uploaded is None:
            st.info("Téléversez une vidéo (mp4, avi, mov, mkv).")
            return
        path = _temp_video(uploaded.name, uploaded.getvalue())
    else:
        demo = _demo_video()
        if demo is None:
            st.warning("Vidéo de démonstration indisponible : les images brutes sont absentes.")
            return
        path, default_box, expected = demo
        st.caption("Une image de test par classe, dans l'ordre : " + ", ".join(expected) + ". Le véhicule change "
                   "toutes les 1,5 s : la classe majoritaire n'a donc pas de sens ici, regardez plutôt la frise. "
                   "Le vote glissant retarde chaque changement de quelques trames.")

    try:
        info = video_info(path)
        first = read_frame(path, 0)
    except VideoInputError as e:
        st.error(str(e))
        return
    st.caption(f"{info.width} × {info.height} px, {info.fps:.1f} images/s, {info.n_frames} trames ({info.duration_s:.1f} s)")

    w, h = info.width, info.height
    d = default_box or (0, 0, w, h)
    c1, c2 = st.columns(2)
    x0, x1 = c1.slider("Zone horizontale (%)", 0, 100, (round(100 * d[0] / w), round(100 * d[2] / w)), key="vx")
    y0, y1 = c2.slider("Zone verticale (%)", 0, 100, (round(100 * d[1] / h), round(100 * d[3] / h)), key="vy")
    c3, c4 = st.columns(2)
    step = c3.slider("Analyser une trame sur", 1, 30, CONFIG.video_frame_step, key="vstep")
    window = c4.slider("Vote sur les dernières prédictions", 1, 15, CONFIG.smoothing_window, key="vwin")
    try:
        roi = box_from_fractions(w, h, x0 / 100, y0 / 100, x1 / 100, y1 / 100)
    except VideoInputError as e:
        st.error(str(e))
        return
    st.image(draw_roi(read_image_from_bgr(first), roi), caption="Première trame et zone analysée", width=480)

    if not st.button("Analyser la vidéo", type="primary"):
        return
    with st.spinner("Analyse des trames…"):
        try:
            result = classify_video(path, predictor, roi=roi, step=step, max_frames=CONFIG.video_max_frames,
                                    smoothing_window=window)
        except VideoInputError as e:
            st.error(str(e))
            return
    m1, m2, m3 = st.columns(3)
    m1.metric("Classe majoritaire", result.majority)
    m2.metric("Accord des trames", f"{100 * result.agreement:.0f} %")
    m3.metric("Trames analysées", len(result.frames))
    rows = pd.DataFrame(result.to_rows())
    st.markdown("**Prédiction lissée au fil de la vidéo**")
    st.scatter_chart(rows, x="temps_s", y="classe_lissée")
    st.dataframe(rows, hide_index=True, height=240)
    # fichier propre à cette analyse : deux sessions simultanées ne s'écrasent pas
    fd, name = tempfile.mkstemp(suffix=".mp4", prefix="vtr_annotee_")
    os.close(fd)
    out = Path(name)
    try:
        write_annotated_video(path, out, result)
        data = out.read_bytes()
    finally:
        out.unlink(missing_ok=True)
    st.download_button("Télécharger la vidéo annotée", data, file_name="video_annotee.mp4", mime="video/mp4")


def read_image_from_bgr(frame):
    from PIL import Image
    return Image.fromarray(frame[..., ::-1].copy())


# ----------------------------------------------------------------------
# Onglet « À propos »
# ----------------------------------------------------------------------
def render_about_tab() -> None:
    st.subheader("Fonctionnement")
    st.markdown(
        "1. **Prétraitement** : niveaux de gris, 64 × 64 pixels (interpolation bilinéaire), valeurs dans [0, 1].\n"
        "2. **DCT globale** de l'image et conservation des 64 premiers coefficients dans l'ordre zigzag "
        "(basses fréquences : silhouette du véhicule).\n"
        "3. **Standardisation** des coefficients (moyenne et écart-type appris sur l'entraînement).\n"
        "4. **SVM à noyau RBF**, six classes (un contre un).\n\n"
        "Le même pipeline, enregistré après l'entraînement, sert à l'évaluation et à cette application."
    )
    st.subheader("Classes")
    st.table(pd.DataFrame({"classe": list(CLASS_LABELS), "description": list(CLASS_LABELS.values())}))
    st.subheader("Limites")
    st.markdown(
        "- **Classification, pas détection** : l'image doit contenir un seul véhicule, déjà recadré.\n"
        "- **Une seule caméra** à l'entraînement : les résultats peuvent être nettement moins bons sur des photos "
        "prises sous un autre angle ou dans un autre décor. Sur des images de test retournées horizontalement "
        "(véhicule dans l'autre sens), la précision tombe à 30 % ; un décalage du véhicule de 10 % de la largeur "
        "lui fait perdre 23 points. Recadrez donc le véhicule au plus juste.\n"
        "- Les classes proches (`truck` / `minibus`, `car` / `pickup`) sont les plus souvent confondues.\n"
        "- Les **scores** affichés sont les sorties de décision du SVM : ce ne sont pas des probabilités. "
        "Quand les deux meilleurs scores sont proches (écart < 1), l'application signale une hésitation : "
        "sur la validation, ces images sont mal classées environ 5 fois plus souvent que les autres (29 % contre 6 %)."
    )
    st.caption("Projet de Vision par ordinateur — MAICS S3. Dataset : Tas et al., 2022 (Zenodo 6634554, CC-BY 4.0).")


def main() -> None:
    st.set_page_config(page_title="Type de véhicule — DCT + SVM", layout="wide")
    st.title(CONFIG.title)
    try:
        predictor = load_model(str(CONFIG.model_path))
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
    render_sidebar(predictor)
    tab_image, tab_video, tab_about = st.tabs(["Image", "Vidéo", "À propos"])
    with tab_image:
        render_image_tab(predictor)
    with tab_video:
        render_video_tab(predictor)
    with tab_about:
        render_about_tab()


main()
