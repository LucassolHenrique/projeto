"""Utilitários geográficos: extração de GPS EXIF e formatação GeoJSON."""

from __future__ import annotations

from io import BytesIO
from typing import Any

from PIL import ExifTags, Image


def _rational_to_float(value: Any) -> float:
    """Converte frações EXIF (IFDRational ou tupla) para float."""
    if isinstance(value, tuple) and len(value) == 2:
        num, den = value
        return float(num) / float(den) if den else 0.0
    return float(value)


def _dms_to_decimal(dms: tuple[Any, Any, Any], ref: str) -> float:
    """Converte graus, minutos e segundos (DMS) em graus decimais."""
    degrees = _rational_to_float(dms[0])
    minutes = _rational_to_float(dms[1])
    seconds = _rational_to_float(dms[2])
    decimal = degrees + (minutes / 60.0) + (seconds / 3600.0)
    if str(ref).upper() in {"S", "W"}:
        decimal = -decimal
    return round(decimal, 6)


def extract_gps_from_image_bytes(image_bytes: bytes) -> tuple[float, float] | None:
    """Extrai (latitude, longitude) dos metadados EXIF da imagem, se existirem."""
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            exif = img.getexif()
            if not exif:
                return None

            gps_tag_id = next(
                (tag_id for tag_id, name in ExifTags.TAGS.items() if name == "GPSInfo"),
                None,
            )
            if gps_tag_id is None:
                return None

            # Pillow >= 8.2 recomenda get_ifd para sub-IFD GPS
            gps_ifd = exif.get_ifd(gps_tag_id) if hasattr(exif, "get_ifd") else exif.get(gps_tag_id)
            if not isinstance(gps_ifd, dict) or not gps_ifd:
                return None

            gps_data = {
                ExifTags.GPSTAGS.get(key, key): val
                for key, val in gps_ifd.items()
            }

            lat_dms = gps_data.get("GPSLatitude")
            lat_ref = gps_data.get("GPSLatitudeRef")
            lon_dms = gps_data.get("GPSLongitude")
            lon_ref = gps_data.get("GPSLongitudeRef")

            if not (lat_dms and lat_ref and lon_dms and lon_ref):
                return None

            lat = _dms_to_decimal(lat_dms, lat_ref)
            lon = _dms_to_decimal(lon_dms, lon_ref)
            if validate_coordinates(lat, lon):
                return (lat, lon)
            return None
    except Exception:
        return None


def validate_coordinates(latitude: float | None, longitude: float | None) -> bool:
    """Valida se latitude e longitude estão dentro dos limites geográficos."""
    if latitude is None or longitude is None:
        return False
    return -90.0 <= float(latitude) <= 90.0 and -180.0 <= float(longitude) <= 180.0


def occurrences_to_geojson(occurrences: list[dict[str, Any]]) -> dict[str, Any]:
    """Exporta ocorrências com geolocalização no formato GeoJSON (compatível com QGIS/Project Sidewalk)."""
    features: list[dict[str, Any]] = []
    for occ in occurrences:
        lat = occ.get("latitude")
        lon = occ.get("longitude")
        if not validate_coordinates(lat, lon):
            continue

        categories = sorted(
            {
                det.get("corrected_category") or det.get("category")
                for det in occ.get("detections", [])
                if det.get("corrected_category") != "nenhum"
            }
        )
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [float(lon), float(lat)],
                },
                "properties": {
                    "id": occ["id"],
                    "created_at": occ["created_at"],
                    "address_note": occ.get("address_note", ""),
                    "categories": categories,
                    "detection_count": len(occ.get("detections", [])),
                    "macvi_status": occ.get("macvi_status"),
                    "macvi_trust_score": occ.get("macvi_trust_score"),
                    "review_status": occ.get("review_status"),
                    "model_mode": occ.get("model_mode"),
                    "reviewer_notes": occ.get("reviewer_notes", ""),
                },
            }
        )

    return {
        "type": "FeatureCollection",
        "features": features,
    }
