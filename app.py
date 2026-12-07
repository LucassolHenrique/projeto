"""Aplicação Streamlit — Detecção de Problemas em Calçadas (ODS 11 + MACVI)."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.config import (
    CATEGORIES,
    CATEGORY_KEYS,
    CUSTOM_MODEL_PATH,
    DEFAULT_MAP_CENTER,
    MACVI_STATUS_LABELS,
    REVIEW_STATUS_LABELS,
    UPLOADS_DIR,
    MacviConfig,
    ensure_directories,
)
from src.database import OccurrenceDatabase
from src.detector import SidewalkDetector, annotate_image
from src.gemini_advisor import (
    AVAILABLE_GEMINI_MODELS,
    GeminiConfigurationError,
    analyze_sidewalk_with_gemini,
    has_env_api_key,
)
from src.geo_utils import extract_gps_from_image_bytes, occurrences_to_geojson
from src.macvi import MacviMonitor, evaluate_image_quality
from src.map_builder import build_location_picker_map, build_occurrences_map

ensure_directories()

st.set_page_config(
    page_title="Acessibilidade Urbana — Detecção em Calçadas",
    page_icon="♿",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_database() -> OccurrenceDatabase:
    return OccurrenceDatabase()


@st.cache_resource
def get_detector(mode: str, custom_model_exists: bool) -> SidewalkDetector:
    # `custom_model_exists` entra na chave de cache para recarregar caso `models/best.pt` seja adicionado
    _ = custom_model_exists
    return SidewalkDetector(mode=mode, custom_model_path=CUSTOM_MODEL_PATH)


def decode_uploaded_image(raw_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def save_image_pair(
    original_bgr: np.ndarray,
    annotated_bgr: np.ndarray,
) -> tuple[str, str]:
    token = uuid.uuid4().hex[:12]
    orig_name = f"{token}_orig.jpg"
    ann_name = f"{token}_annotated.jpg"
    cv2.imwrite(str(UPLOADS_DIR / orig_name), original_bgr)
    cv2.imwrite(str(UPLOADS_DIR / ann_name), annotated_bgr)
    return orig_name, ann_name


def render_category_legend() -> None:
    cols = st.columns(len(CATEGORIES))
    for col, spec in zip(cols, CATEGORIES.values()):
        col.markdown(
            f"""
            <div style="border-left: 5px solid {spec.color_hex}; padding: 6px 10px;
                        background: rgba(128,128,128,0.08); border-radius: 4px;">
                <strong>{spec.label}</strong><br/>
                <span style="font-size: 0.85em; opacity: 0.85;">{spec.description}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_macvi_alerts(alerts: list[dict[str, Any]]) -> None:
    if not alerts:
        st.success("Nenhum alerta de incerteza ou inconsistência identificado pela MACVI.")
        return

    for alert in alerts:
        sev = alert.get("severity", "media")
        title = alert.get("title", "Alerta MACVI")
        detail = alert.get("detail", "")
        code = alert.get("code", "")
        msg = f"**[{code}] {title}** — {detail}"
        if sev == "alta":
            st.error(msg)
        elif sev == "media":
            st.warning(msg)
        else:
            st.info(msg)


def render_sidebar() -> tuple[str, MacviConfig, dict[str, Any]]:
    st.sidebar.title("Configurações")
    has_custom = CUSTOM_MODEL_PATH.exists()

    if has_custom:
        st.sidebar.success(f"Modelo customizado encontrado: `{CUSTOM_MODEL_PATH.name}`")
    else:
        st.sidebar.info(
            "Nenhum modelo treinado em `models/best.pt`. "
            "Usando modo protótipo até você treinar o YOLO."
        )

    mode_options = {
        "Automático (usa models/best.pt se existir)": "auto",
        "Protótipo (YOLO base + OpenCV)": "yolo_demo",
        "OpenCV offline (sem pesos .pt)": "opencv_fallback",
    }
    if has_custom:
        mode_options["Modelo YOLO customizado (models/best.pt)"] = "custom_yolo"

    selected_label = st.sidebar.selectbox(
        "Motor de Detecção",
        options=list(mode_options.keys()),
        index=0,
    )
    selected_mode = mode_options[selected_label]

    st.sidebar.divider()
    st.sidebar.subheader("Camada MACVI (Experimental)")

    min_conf = st.sidebar.slider(
        "Confiança mínima de detecção",
        min_value=0.10,
        max_value=0.80,
        value=0.25,
        step=0.05,
        help="Detecções abaixo deste valor são descartadas.",
    )
    high_conf = st.sidebar.slider(
        "Limiar de aprovação automática",
        min_value=0.40,
        max_value=0.95,
        value=0.65,
        step=0.05,
        help="Detecções entre a confiança mínima e este valor entram na zona de incerteza MACVI.",
    )
    iou_conflict = st.sidebar.slider(
        "IoU para conflito entre classes",
        min_value=0.25,
        max_value=0.85,
        value=0.50,
        step=0.05,
        help="Sobreposição mínima entre caixas de classes diferentes para disparar alerta de inconsistência.",
    )
    min_sharpness = st.sidebar.slider(
        "Nitidez mínima (Laplaciano)",
        min_value=10.0,
        max_value=150.0,
        value=55.0,
        step=5.0,
    )
    enable_tta = st.sidebar.checkbox(
        "Verificar consistência sob espelhamento (TTA)",
        value=True,
        help="Reexecuta a inferência na imagem espelhada horizontalmente para detectar instabilidade do modelo.",
    )

    macvi_cfg = MacviConfig(
        min_detection_conf=min_conf,
        high_confidence_threshold=max(high_conf, min_conf + 0.05),
        iou_conflict_threshold=iou_conflict,
        min_sharpness_laplacian=min_sharpness,
        enable_tta_consistency=enable_tta,
    )

    st.sidebar.divider()
    st.sidebar.subheader("Segunda IA — Google Gemini")

    api_key_input = st.sidebar.text_input(
        "GEMINI_API_KEY (opcional)",
        type="password",
        placeholder="Cole sua chave do Google AI Studio ou use variável de ambiente",
    )
    cleaned_key = api_key_input.strip()
    if cleaned_key:
        st.sidebar.caption("Chave Gemini informada nesta sessão.")
    elif has_env_api_key():
        st.sidebar.caption("Chave Gemini detectada via variável de ambiente `GEMINI_API_KEY`.")
    else:
        st.sidebar.caption(
            "Sem chave configurada: o detector local (YOLO + OpenCV + MACVI) segue funcionando normalmente."
        )

    gemini_model = st.sidebar.selectbox(
        "Modelo Gemini",
        options=AVAILABLE_GEMINI_MODELS,
        index=0,
    )
    auto_run_gemini = st.sidebar.checkbox(
        "Executar segunda opinião Gemini automaticamente",
        value=False,
        help="Quando ativo e com chave configurada, consulta o Gemini logo após a análise local.",
    )
    gemini_cfg: dict[str, Any] = {
        "api_key": cleaned_key,
        "model": gemini_model,
        "auto_run": auto_run_gemini,
    }

    st.sidebar.divider()
    st.sidebar.caption(
        "ODS 11 — Cidades e Comunidades Sustentáveis.\n"
        "Stack: Python • YOLO • OpenCV • Gemini • Streamlit • SQLite • Folium • MACVI"
    )
    return selected_mode, macvi_cfg, gemini_cfg


def render_gemini_report_card(report: dict[str, Any]) -> None:
    """Exibe o laudo multimodal estruturado do Google Gemini e o protocolo 156."""
    risk = str(report.get("nivel_risco", "moderado")).lower()
    risk_labels = {
        "baixo": "🟢 Baixo",
        "moderado": "🟡 Moderado",
        "alto": "🟠 Alto",
        "critico": "🔴 Crítico",
    }
    st.markdown(f"**Nível de risco:** {risk_labels.get(risk, risk.upper())}")
    st.markdown(f"**Resumo executivo:** {report.get('resumo_executivo', '')}")

    grupos = report.get("grupos_mais_afetados") or []
    if grupos:
        st.markdown(f"**Grupos mais afetados:** {', '.join(str(g) for g in grupos)}")

    st.markdown(f"**Validação MACVI / YOLO:** {report.get('validacao_macvi', '')}")
    st.markdown(f"**Ação recomendada:** {report.get('acao_recomendada', '')}")
    st.markdown("**Texto pronto para protocolo 156 (Prefeitura):**")
    st.code(report.get("texto_protocolo_prefeitura", ""), language=None)


def tab_analyze_photo(
    db: OccurrenceDatabase,
    mode: str,
    macvi_cfg: MacviConfig,
    gemini_cfg: dict[str, Any],
) -> None:
    st.subheader("Enviar fotografia da calçada para análise")
    render_category_legend()
    st.write("")

    source_choice = st.radio(
        "Origem da imagem",
        options=["Enviar arquivo (JPG/PNG)", "Capturar pela câmera"],
        horizontal=True,
    )

    uploaded_bytes: bytes | None = None
    if source_choice == "Enviar arquivo (JPG/PNG)":
        uploaded = st.file_uploader(
            "Selecione uma foto de calçada",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded is not None:
            uploaded_bytes = uploaded.getvalue()
    else:
        camera_img = st.camera_input("Fotografar calçada")
        if camera_img is not None:
            uploaded_bytes = camera_img.getvalue()

    # Inicializa coordenadas selecionadas na sessão
    if "picker_lat" not in st.session_state:
        st.session_state["picker_lat"] = DEFAULT_MAP_CENTER[0]
        st.session_state["picker_lon"] = DEFAULT_MAP_CENTER[1]
        st.session_state["last_exif_hash"] = None

    if uploaded_bytes is not None:
        img_hash = hash(uploaded_bytes)
        if st.session_state.get("last_exif_hash") != img_hash:
            exif_gps = extract_gps_from_image_bytes(uploaded_bytes)
            st.session_state["last_exif_hash"] = img_hash
            st.session_state["exif_detected"] = exif_gps is not None
            if exif_gps is not None:
                st.session_state["picker_lat"], st.session_state["picker_lon"] = exif_gps

    col_loc, col_preview = st.columns([1.05, 1.35], gap="large")

    with col_loc:
        st.markdown("#### 1. Localização da ocorrência")
        if st.session_state.get("exif_detected"):
            st.success("Coordenadas GPS extraídas automaticamente dos metadados EXIF da foto!")
        else:
            st.caption("Clique no mapa abaixo ou informe latitude/longitude manualmente.")

        c_lat, c_lon = st.columns(2)
        lat_val = c_lat.number_input(
            "Latitude",
            value=float(st.session_state["picker_lat"]),
            format="%.6f",
            min_value=-90.0,
            max_value=90.0,
        )
        lon_val = c_lon.number_input(
            "Longitude",
            value=float(st.session_state["picker_lon"]),
            format="%.6f",
            min_value=-180.0,
            max_value=180.0,
        )
        st.session_state["picker_lat"] = lat_val
        st.session_state["picker_lon"] = lon_val

        address_note = st.text_input(
            "Endereço ou ponto de referência (opcional)",
            placeholder="Ex.: Av. Borges de Medeiros, 500 — próximo ao ponto de ônibus",
        )

        picker_map = build_location_picker_map(lat_val, lon_val)
        picker_state = st_folium(
            picker_map,
            height=290,
            width=None,
            key="location_picker_map",
            returned_objects=["last_clicked"],
        )
        if picker_state and picker_state.get("last_clicked"):
            clicked = picker_state["last_clicked"]
            new_lat = round(float(clicked["lat"]), 6)
            new_lon = round(float(clicked["lng"]), 6)
            if abs(new_lat - lat_val) > 1e-6 or abs(new_lon - lon_val) > 1e-6:
                st.session_state["picker_lat"] = new_lat
                st.session_state["picker_lon"] = new_lon
                st.rerun()

    with col_preview:
        st.markdown("#### 2. Detecção YOLO + Monitoramento MACVI")
        if uploaded_bytes is None:
            st.info("Envie ou capture uma fotografia para executar a detecção.")
            return

        image_bgr = decode_uploaded_image(uploaded_bytes)
        if image_bgr is None:
            st.error("Não foi possível decodificar a imagem enviada.")
            return

        if st.button("Analisar calçada", type="primary", use_container_width=True):
            with st.spinner("Executando detecção e auditoria MACVI..."):
                detector = get_detector(mode, CUSTOM_MODEL_PATH.exists())
                outcome = detector.detect(
                    image_bgr,
                    conf_threshold=macvi_cfg.min_detection_conf,
                    run_tta_flip=macvi_cfg.enable_tta_consistency,
                )
                image_metrics = evaluate_image_quality(image_bgr)
                monitor = MacviMonitor(macvi_cfg)
                macvi_report = monitor.evaluate(
                    detections=outcome.detections,
                    image_shape=image_bgr.shape[:2],
                    image_metrics=image_metrics,
                    flipped_detections=outcome.flipped_detections,
                )
                annotated_bgr = annotate_image(image_bgr, outcome.detections)
                gemini_report_dict: dict[str, Any] | None = None
                gemini_error_msg: str | None = None

                if gemini_cfg["auto_run"] and (gemini_cfg["api_key"] or has_env_api_key()):
                    with st.spinner("Consultando segunda opinião multimodal no Google Gemini..."):
                        try:
                            g_res = analyze_sidewalk_with_gemini(
                                image_bgr=image_bgr,
                                detections=outcome.detections,
                                macvi_report=macvi_report,
                                address_note=address_note,
                                latitude=st.session_state["picker_lat"],
                                longitude=st.session_state["picker_lon"],
                                api_key=gemini_cfg["api_key"] or None,
                                model=gemini_cfg["model"],
                            )
                            gemini_report_dict = g_res.model_dump()
                        except GeminiConfigurationError as exc:
                            gemini_error_msg = str(exc)
                        except Exception as exc:
                            gemini_error_msg = f"Não foi possível consultar o Gemini agora: {exc}"

                st.session_state["last_analysis"] = {
                    "original_bgr": image_bgr,
                    "annotated_bgr": annotated_bgr,
                    "outcome": outcome,
                    "macvi_report": macvi_report,
                    "gemini_report": gemini_report_dict,
                    "gemini_error": gemini_error_msg,
                    "saved_id": None,
                }

        analysis = st.session_state.get("last_analysis")
        if not analysis:
            st.image(
                cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
                caption="Pré-visualização da imagem enviada",
                use_container_width=True,
            )
            return

        outcome = analysis["outcome"]
        macvi_report = analysis["macvi_report"]
        annotated_rgb = cv2.cvtColor(analysis["annotated_bgr"], cv2.COLOR_BGR2RGB)

        st.caption(outcome.mode_notice)
        st.image(
            annotated_rgb,
            caption=f"Resultado anotado ({len(outcome.detections)} detecção(ões))",
            use_container_width=True,
        )

        # Métricas MACVI
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Detecções", len(outcome.detections))
        m2.metric("Confiabilidade MACVI", f"{macvi_report.trust_score:.0%}")
        m3.metric("Nitidez", f"{macvi_report.image_metrics.get('sharpness', 0):.0f}")
        m4.metric("Status MACVI", MACVI_STATUS_LABELS.get(macvi_report.status, macvi_report.status))

        st.markdown(f"**Resumo MACVI:** {macvi_report.summary}")
        render_macvi_alerts([a.to_dict() for a in macvi_report.alerts])

        if outcome.detections:
            det_rows = []
            for idx, det in enumerate(outcome.detections, start=1):
                spec = CATEGORIES.get(det.category)
                det_rows.append(
                    {
                        "#": idx,
                        "Categoria": spec.label if spec else det.category,
                        "Confiança": f"{det.confidence:.1%}",
                        "Sinalizado MACVI": "Sim" if det.is_uncertain else "Não",
                        "Origem": det.source_label or outcome.active_mode,
                    }
                )
            st.dataframe(pd.DataFrame(det_rows), use_container_width=True, hide_index=True)

        st.markdown("#### ✨ Segunda Opinião Multimodal & Protocolo 156 (Google Gemini)")
        if analysis.get("gemini_error"):
            st.warning(analysis["gemini_error"])

        btn_label = (
            "Gerar laudo técnico e protocolo 156 com Gemini"
            if analysis.get("gemini_report") is None
            else "Atualizar laudo técnico com Gemini"
        )
        if st.button(btn_label, key="btn_run_gemini", use_container_width=True):
            with st.spinner("Consultando segunda opinião multimodal no Google Gemini..."):
                try:
                    g_res = analyze_sidewalk_with_gemini(
                        image_bgr=analysis["original_bgr"],
                        detections=outcome.detections,
                        macvi_report=macvi_report,
                        address_note=address_note,
                        latitude=st.session_state["picker_lat"],
                        longitude=st.session_state["picker_lon"],
                        api_key=gemini_cfg["api_key"] or None,
                        model=gemini_cfg["model"],
                    )
                    analysis["gemini_report"] = g_res.model_dump()
                    analysis["gemini_error"] = None
                except GeminiConfigurationError as exc:
                    st.warning(str(exc))
                except Exception as exc:
                    st.warning(f"Não foi possível consultar o Gemini agora: {exc}")

        if analysis.get("gemini_report"):
            render_gemini_report_card(analysis["gemini_report"])

        # Persistência no SQLite
        if analysis["saved_id"] is None:
            if st.button("Registrar ocorrência no mapa e banco SQLite", type="secondary", use_container_width=True):
                orig_file, ann_file = save_image_pair(
                    analysis["original_bgr"],
                    analysis["annotated_bgr"],
                )
                occ_id = db.save_occurrence(
                    image_filename=orig_file,
                    annotated_filename=ann_file,
                    latitude=st.session_state["picker_lat"],
                    longitude=st.session_state["picker_lon"],
                    address_note=address_note,
                    model_mode=outcome.active_mode,
                    macvi_status=macvi_report.status,
                    macvi_trust_score=macvi_report.trust_score,
                    macvi_alerts=[a.to_dict() for a in macvi_report.alerts],
                    image_metrics=macvi_report.image_metrics,
                    detections=[d.to_dict() for d in outcome.detections],
                    gemini_report=analysis.get("gemini_report"),
                )
                analysis["saved_id"] = occ_id
                if macvi_report.needs_human_review:
                    st.warning(
                        f"Ocorrência #{occ_id} salva e enviada para a **Fila MACVI (Revisão Humana)**."
                    )
                else:
                    st.success(f"Ocorrência #{occ_id} registrada com sucesso no mapa urbano!")
        else:
            st.success(f"Já registrada no banco com ID #{analysis['saved_id']}.")


def tab_map_view(db: OccurrenceDatabase) -> None:
    st.subheader("Mapa de Problemas de Acessibilidade Urbana")

    f1, f2, f3, f4 = st.columns([2, 2, 1, 1])
    selected_cats = f1.multiselect(
        "Filtrar categorias",
        options=CATEGORY_KEYS,
        default=CATEGORY_KEYS,
        format_func=lambda k: CATEGORIES[k].label,
    )
    status_options = list(REVIEW_STATUS_LABELS.keys())
    selected_statuses = f2.multiselect(
        "Status de validação",
        options=status_options,
        default=["auto_aprovado", "aprovado", "corrigido", "pendente"],
        format_func=lambda k: REVIEW_STATUS_LABELS[k],
    )
    show_heatmap = f3.checkbox("Mapa de calor", value=False)
    cluster_markers = f4.checkbox("Agrupar pinos", value=False)

    occurrences = db.list_occurrences(
        categories=selected_cats if selected_cats else None,
        review_statuses=selected_statuses if selected_statuses else None,
    )

    st.caption(
        f"Exibindo **{len(occurrences)}** ocorrência(s). "
        "Cores dos pinos: Vermelho = Pavimento Danificado | Laranja = Desnível | "
        "Roxo = Obstáculo | Azul-acinzentado = Em revisão MACVI."
    )

    fmap = build_occurrences_map(
        occurrences,
        show_heatmap=show_heatmap,
        cluster_markers=cluster_markers,
    )
    st_folium(fmap, height=520, width=None, key="urban_occurrences_map", returned_objects=[])

    if occurrences:
        rows = []
        for occ in occurrences:
            cats = sorted(
                {
                    CATEGORIES[c].label if c in CATEGORIES else c
                    for d in occ["detections"]
                    for c in [d.get("corrected_category") or d.get("category")]
                    if c != "nenhum"
                }
            )
            rows.append(
                {
                    "ID": occ["id"],
                    "Data (UTC)": occ["created_at"],
                    "Local": occ["address_note"] or "—",
                    "Categorias": ", ".join(cats) if cats else "Sem detecções",
                    "Detecções": len(occ["detections"]),
                    "Confiabilidade MACVI": f"{occ['macvi_trust_score']:.0%}",
                    "Status": REVIEW_STATUS_LABELS.get(occ["review_status"], occ["review_status"]),
                    "Latitude": occ["latitude"],
                    "Longitude": occ["longitude"],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info(
            "Nenhuma ocorrência corresponde aos filtros atuais. "
            "Envie uma foto na aba **Analisar Calçada** ou carregue dados de exemplo na aba **Painel & Dados**."
        )


def tab_macvi_review_queue(db: OccurrenceDatabase) -> None:
    st.subheader("Fila MACVI — Revisão Humana de Casos Incertos ou Inconsistentes")
    st.caption(
        "A camada MACVI encaminha automaticamente detecções em zona de incerteza, "
        "conflitos entre categorias sobrepostas, imagens degradadas ou instabilidade sob espelhamento (TTA)."
    )

    pending = db.list_occurrences(only_pending_review=True)
    if not pending:
        st.success("Fila de revisão limpa! Nenhuma ocorrência pendente no momento.")
        return

    st.info(f"**{len(pending)}** ocorrência(s) aguardando avaliação humana.")

    for occ in pending:
        occ_id = occ["id"]
        header = (
            f"Ocorrência #{occ_id} — Confiabilidade MACVI: {occ['macvi_trust_score']:.0%} — "
            f"{occ['address_note'] or 'Sem endereço informado'}"
        )
        with st.expander(header, expanded=True):
            c_img, c_info = st.columns([1.0, 1.3], gap="large")

            with c_img:
                ann_file = occ.get("annotated_filename")
                img_path = (UPLOADS_DIR / ann_file) if ann_file else None
                if img_path and img_path.exists():
                    img_bgr = cv2.imread(str(img_path))
                    if img_bgr is not None:
                        st.image(
                            cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                            caption=f"Imagem anotada (ID #{occ_id})",
                            use_container_width=True,
                        )
                else:
                    st.info("Registro demonstrativo sem imagem anexada.")

                metrics = occ.get("image_metrics") or {}
                if metrics:
                    st.caption(
                        f"Métricas da imagem — Nitidez: {metrics.get('sharpness', 0):.1f} | "
                        f"Brilho: {metrics.get('brightness', 0):.1f} | "
                        f"Contraste: {metrics.get('contrast', 0):.1f}"
                    )

            with c_info:
                st.markdown("**Alertas registrados pela MACVI:**")
                render_macvi_alerts(occ.get("macvi_alerts", []))

                g_occ = occ.get("gemini_report")
                if g_occ:
                    st.info(
                        f"**Segunda opinião Gemini (Risco: {str(g_occ.get('nivel_risco', '')).upper()}):** "
                        f"{g_occ.get('validacao_macvi', '')}"
                    )

                st.markdown("**Detecções para conferência / correção:**")
                corrections: dict[int, str] = {}
                option_keys = CATEGORY_KEYS + ["nenhum"]
                option_labels = {k: CATEGORIES[k].label for k in CATEGORY_KEYS}
                option_labels["nenhum"] = "Remover (falso positivo)"

                for idx, det in enumerate(occ.get("detections", []), start=1):
                    det_id = det["id"]
                    default_cat = det.get("corrected_category") or det["category"]
                    default_idx = option_keys.index(default_cat) if default_cat in option_keys else 0
                    chosen = st.selectbox(
                        f"Detecção #{idx} (original: {CATEGORIES.get(det['category']).label if det['category'] in CATEGORIES else det['category']}, conf={det['confidence']:.0%})",
                        options=option_keys,
                        index=default_idx,
                        format_func=lambda k: option_labels[k],
                        key=f"rev_det_{occ_id}_{det_id}",
                    )
                    corrections[det_id] = chosen

                reviewer_notes = st.text_input(
                    "Observação do avaliador",
                    placeholder="Ex.: Confirmado desnível de ~4 cm na placa de concreto.",
                    key=f"rev_note_{occ_id}",
                )

                b1, b2, b3 = st.columns(3)
                if b1.button("Aprovar como está", key=f"btn_ok_{occ_id}", type="primary", use_container_width=True):
                    db.submit_human_review(occ_id, decision="aprovado", reviewer_notes=reviewer_notes)
                    st.success(f"Ocorrência #{occ_id} aprovada.")
                    st.rerun()

                if b2.button("Salvar correções", key=f"btn_fix_{occ_id}", use_container_width=True):
                    db.submit_human_review(
                        occ_id,
                        decision="corrigido",
                        reviewer_notes=reviewer_notes,
                        category_corrections=corrections,
                    )
                    st.success(f"Correções da ocorrência #{occ_id} registradas.")
                    st.rerun()

                if b3.button("Rejeitar (Falso Positivo)", key=f"btn_rej_{occ_id}", use_container_width=True):
                    db.submit_human_review(occ_id, decision="rejeitado", reviewer_notes=reviewer_notes)
                    st.warning(f"Ocorrência #{occ_id} marcada como falso positivo.")
                    st.rerun()


def tab_dashboard(db: OccurrenceDatabase) -> None:
    st.subheader("Painel de Monitoramento, Exportação e Utilitários")

    stats = db.get_summary_metrics()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Ocorrências Totais", stats["total_occurrences"])
    c2.metric("Aprovadas Auto (MACVI)", stats["auto_approved"])
    c3.metric("Fila Revisão MACVI", stats["pending_review"])
    c4.metric("Revisadas por Humanos", stats["reviewed_count"])
    c5.metric("Confiabilidade Média", f"{stats['avg_trust_score']:.0%}")

    st.divider()
    col_chart, col_actions = st.columns([1.4, 1.0], gap="large")

    with col_chart:
        st.markdown("#### Ocorrências válidas por categoria")
        cat_counts = {
            CATEGORIES[k].label: stats["by_category"].get(k, 0) for k in CATEGORY_KEYS
        }
        chart_df = pd.DataFrame(
            {"Categoria": list(cat_counts.keys()), "Quantidade": list(cat_counts.values())}
        ).set_index("Categoria")
        st.bar_chart(chart_df)

    with col_actions:
        st.markdown("#### Exportação de Dados (CSV & GeoJSON)")
        all_occ = db.list_occurrences(limit=2000)

        if all_occ:
            flat_rows = []
            for occ in all_occ:
                cats = [
                    d.get("corrected_category") or d.get("category")
                    for d in occ["detections"]
                    if (d.get("corrected_category") or d.get("category")) != "nenhum"
                ]
                flat_rows.append(
                    {
                        "id": occ["id"],
                        "created_at": occ["created_at"],
                        "latitude": occ["latitude"],
                        "longitude": occ["longitude"],
                        "address_note": occ["address_note"],
                        "categories": ";".join(cats),
                        "detection_count": len(cats),
                        "model_mode": occ["model_mode"],
                        "macvi_status": occ["macvi_status"],
                        "macvi_trust_score": occ["macvi_trust_score"],
                        "review_status": occ["review_status"],
                        "reviewer_notes": occ["reviewer_notes"],
                    }
                )
            csv_bytes = pd.DataFrame(flat_rows).to_csv(index=False).encode("utf-8")
            geojson_bytes = json.dumps(
                occurrences_to_geojson(all_occ),
                ensure_ascii=False,
                indent=2,
            ).encode("utf-8")

            st.download_button(
                "Baixar CSV das ocorrências",
                data=csv_bytes,
                file_name="ocorrencias_calcadas.csv",
                mime="text/csv",
                use_container_width=True,
            )
            st.download_button(
                "Baixar GeoJSON (compatível com QGIS / mapas)",
                data=geojson_bytes,
                file_name="ocorrencias_calcadas.geojson",
                mime="application/geo+json",
                use_container_width=True,
            )
        else:
            st.caption("Registre ou importe ocorrências para habilitar a exportação.")

        st.divider()
        st.markdown("#### Dados de Demonstração")
        if st.button("Carregar 4 exemplos em Porto Alegre (Mapa + Fila MACVI)", use_container_width=True):
            count = db.seed_demo_occurrences()
            st.success(f"{count} ocorrências demonstrativas inseridas no SQLite!")
            st.rerun()


def main() -> None:
    st.title("♿ Detecção de Problemas em Calçadas — Acessibilidade Urbana")
    st.caption(
        "Visão computacional com YOLO + OpenCV, segunda opinião multimodal com Google Gemini, "
        "mapeamento geográfico com Folium, armazenamento em SQLite e monitoramento experimental com MACVI."
    )

    db = get_database()
    mode, macvi_cfg, gemini_cfg = render_sidebar()

    pending_count = db.get_summary_metrics()["pending_review"]
    macvi_tab_title = f"🔍 Fila MACVI ({pending_count})" if pending_count else "🔍 Fila MACVI"

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📷 Analisar Calçada",
            "🗺️ Mapa de Acessibilidade",
            macvi_tab_title,
            "📊 Painel & Dados",
        ]
    )

    with tab1:
        tab_analyze_photo(db, mode, macvi_cfg, gemini_cfg)
    with tab2:
        tab_map_view(db)
    with tab3:
        tab_macvi_review_queue(db)
    with tab4:
        tab_dashboard(db)


if __name__ == "__main__":
    main()
