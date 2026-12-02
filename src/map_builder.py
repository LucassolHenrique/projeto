"""Construção de mapas interativos com Folium para visualização dos problemas urbanos."""

from __future__ import annotations

import html
from typing import Any

import folium
from folium.plugins import HeatMap, MarkerCluster

from src.config import (
    CATEGORIES,
    DEFAULT_MAP_CENTER,
    DEFAULT_MAP_ZOOM,
    MACVI_STATUS_LABELS,
    REVIEW_STATUS_LABELS,
)
from src.geo_utils import validate_coordinates


def _primary_category(occurrence: dict[str, Any]) -> str | None:
    detections = occurrence.get("detections", [])
    valid = [
        d for d in detections if (d.get("corrected_category") or d.get("category")) != "nenhum"
    ]
    if not valid:
        return None
    best = max(valid, key=lambda d: float(d.get("confidence", 0.0)))
    return best.get("corrected_category") or best.get("category")


def build_occurrences_map(
    occurrences: list[dict[str, Any]],
    *,
    center: tuple[float, float] | None = None,
    zoom: int = DEFAULT_MAP_ZOOM,
    show_heatmap: bool = False,
    cluster_markers: bool = False,
) -> folium.Map:
    """Gera um mapa Folium com marcadores coloridos por categoria e status MACVI."""
    geo_occurrences = [
        o for o in occurrences if validate_coordinates(o.get("latitude"), o.get("longitude"))
    ]

    if center is None:
        if geo_occurrences:
            avg_lat = sum(float(o["latitude"]) for o in geo_occurrences) / len(geo_occurrences)
            avg_lon = sum(float(o["longitude"]) for o in geo_occurrences) / len(geo_occurrences)
            center = (avg_lat, avg_lon)
        else:
            center = DEFAULT_MAP_CENTER

    fmap = folium.Map(location=center, zoom_start=zoom, tiles="OpenStreetMap")

    target_layer: Any = MarkerCluster(name="Ocorrências").add_to(fmap) if cluster_markers else fmap
    heat_points: list[list[float]] = []

    for occ in geo_occurrences:
        lat = float(occ["latitude"])
        lon = float(occ["longitude"])
        primary_cat = _primary_category(occ)
        spec = CATEGORIES.get(primary_cat or "")

        review_status = occ.get("review_status", "")
        if review_status == "rejeitado":
            marker_color = "lightgray"
            marker_icon = "times"
        elif review_status == "pendente":
            marker_color = "cadetblue"
            marker_icon = "question"
        elif spec:
            marker_color = spec.folium_color
            marker_icon = spec.folium_icon
        else:
            marker_color = "green"
            marker_icon = "check"

        cat_badges = []
        for det in occ.get("detections", []):
            eff_cat = det.get("corrected_category") or det.get("category")
            if eff_cat == "nenhum":
                continue
            cspec = CATEGORIES.get(eff_cat)
            label = cspec.label if cspec else eff_cat
            conf = float(det.get("confidence", 0.0))
            cat_badges.append(f"<li><b>{html.escape(label)}</b> ({conf:.0%})</li>")

        det_html = f"<ul style='margin:4px 0;padding-left:16px'>{''.join(cat_badges)}</ul>" if cat_badges else "<p>Sem detecções ativas.</p>"
        address = html.escape(occ.get("address_note") or "Sem endereço informado")
        macvi_label = html.escape(MACVI_STATUS_LABELS.get(occ.get("macvi_status", ""), occ.get("macvi_status", "")))
        review_label = html.escape(REVIEW_STATUS_LABELS.get(review_status, review_status))
        trust = float(occ.get("macvi_trust_score", 0.0))

        popup_html = f"""
        <div style="font-family:sans-serif;min-width:220px;font-size:12px;">
            <div style="font-weight:700;font-size:13px;margin-bottom:4px;">Ocorrência #{occ['id']}</div>
            <div><b>Local:</b> {address}</div>
            <div><b>Status:</b> {review_label}</div>
            <div><b>MACVI:</b> {macvi_label} ({trust:.0%})</div>
            <div style="margin-top:4px;"><b>Detecções:</b>{det_html}</div>
            <div style="color:#666;font-size:11px;">Coord: {lat:.5f}, {lon:.5f}</div>
        </div>
        """

        folium.Marker(
            location=[lat, lon],
            popup=folium.Popup(popup_html, max_width=300),
            tooltip=f"#{occ['id']} — {spec.label if spec else 'Registro'} ({review_label})",
            icon=folium.Icon(color=marker_color, icon=marker_icon, prefix="fa"),
        ).add_to(target_layer)

        if review_status != "rejeitado" and primary_cat is not None:
            weight = max(0.3, min(1.0, len(occ.get("detections", [])) * 0.45))
            heat_points.append([lat, lon, weight])

    if show_heatmap and heat_points:
        HeatMap(heat_points, radius=24, blur=18, min_opacity=0.35, name="Pontos críticos").add_to(fmap)

    folium.LayerControl().add_to(fmap)
    return fmap


def build_location_picker_map(latitude: float, longitude: float, zoom: int = 16) -> folium.Map:
    """Cria um mapa Folium simples para seleção/ajuste da localização de uma foto."""
    fmap = folium.Map(location=[latitude, longitude], zoom_start=zoom, tiles="OpenStreetMap")
    folium.Marker(
        location=[latitude, longitude],
        tooltip="Local selecionado (clique no mapa para mover)",
        icon=folium.Icon(color="blue", icon="map-pin", prefix="fa"),
    ).add_to(fmap)
    return fmap
