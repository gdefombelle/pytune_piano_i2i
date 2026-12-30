from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple, Callable
from datetime import datetime, timezone

from pytune_llm.i2i_client import I2IError, call_image_to_image
from pytune_data import db
from pytune_data.models import PianoIdentificationSession, User, UserPianoModel
from pytune_data.piano_data_service import get_upm_by_session
from pytune_data.minio_utils import (
    upload_generated_image_bytes,
    download_from_minio_url,
)

# EXIF / GEO utils
from pytune_helpers_images.exif_gps import (
    extract_gps_from_exifread,
    get_city_country_from_image,
    reverse_geocode_from_gps,
)

# Logger
from simple_logger.logger import SimpleLogger, get_logger
logger: SimpleLogger = get_logger("pytune_piano.beautify")

# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

def fmt(x):
    return (str(x).strip() if x is not None else None) or ""


def extract_emotional_cues(context_snapshot: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not context_snapshot:
        return {}
    return {
        "sheet_title": context_snapshot.get("sheet_title"),
        "sheet_level": context_snapshot.get("sheet_level"),
        "sheet_style": context_snapshot.get("sheet_style"),
        "inferred_scene": context_snapshot.get("inferred_scene"),
        "estimated_value_eur": context_snapshot.get("estimated_value_eur"),
        "value_confidence": context_snapshot.get("value_confidence"),
        "age_method": context_snapshot.get("age_method"),
    }


def pick_city_country_from_session_or_user(
    session: PianoIdentificationSession,
    user: User,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Resolve (city, country) with cache + EXIF + user fallback.
    """
    extra: Dict[str, Any] = session.extra_data or {}
    cached = extra.get("resolved_city_country") or {}
    if cached.get("city") or cached.get("country"):
        return cached.get("city"), cached.get("country")

    # user fallback
    default_city = (
        getattr(user, "city", None)
        or (user.location_details or {}).get("city")
    )
    default_country = (
        getattr(user, "country", None)
        or (user.location_details or {}).get("country")
    )

    # EXIF from stored metadata
    for meta in getattr(session, "photo_metadata", []) or []:
        gps = extract_gps_from_exifread(meta or {})
        if gps:
            lat = gps.get("latitude") or gps.get("lat")
            lon = gps.get("longitude") or gps.get("lon")
            if lat is not None and lon is not None:
                city, country = reverse_geocode_from_gps(lat, lon)
                if city or country:
                    extra["resolved_city_country"] = {
                        "city": city,
                        "country": country,
                        "source": "session.photo_metadata",
                    }
                    session.extra_data = extra
                    return city, country

    # EXIF from images
    for url in getattr(session, "image_urls", []) or []:
        try:
            city, country = get_city_country_from_image(
                url, default_city, default_country
            )
            if city or country:
                extra["resolved_city_country"] = {
                    "city": city,
                    "country": country,
                    "source": "image_exif",
                }
                session.extra_data = extra
                return city, country
        except Exception as e:
            logger.warning(f"EXIF read failed for {url}: {e}")

    extra["resolved_city_country"] = {
        "city": default_city,
        "country": default_country,
        "source": "user_profile",
    }
    session.extra_data = extra
    return default_city, default_country


# ─────────────────────────────────────────────────────────────
# TYPES
# ─────────────────────────────────────────────────────────────

PromptRenderer = Callable[[str, Dict[str, Any]], str]
EmailSender = Callable[[str, str, str, bool], Any]


# ─────────────────────────────────────────────────────────────
# MAIN SERVICE
# ─────────────────────────────────────────────────────────────

IMAGE_SUBJECT = {
    "fr": "🎁 L’image de votre piano sublimée par PyTune",
    "en": "🎁 Your Piano Image, Sublimed by PyTune",
}


@db.ensure_db_initialized
async def run_piano_beautify_tasks(
    session_id: str,
    user: User,
    *,
    style: str = "nocturne romantique",
    prompt_renderer: PromptRenderer,
    email_html_renderer: Callable[[Dict[str, Any]], str] | None = None,
    send_email: EmailSender | None = None,
    reporter=None,
    recipient_email: Optional[str] = None,
    lang: str = "en",
) -> Dict[str, Any]:
    """
    Piano Beautify Service (domain-pure)

    - Télécharge les images depuis MinIO
    - Appelle l'I2I en BYTES ONLY
    - Upload le résultat dans MinIO
    - Met à jour la session
    - Envoie l'email (optionnel)
    """

    session = await PianoIdentificationSession.get_or_none(id=session_id)
    if not session:
        raise ValueError("Session not found")

    upm: Optional[UserPianoModel] = await get_upm_by_session(session_id, user.id)

    image_urls: List[str] = session.image_urls or []
    if not image_urls:
        raise ValueError("No photos in session")

    # Load base images FROM MINIO → BYTES
    base_images: List[bytes] = []
    for url in image_urls:
        try:
            base_images.append(download_from_minio_url(url))
        except Exception as e:
            logger.error(f"Failed to load base image {url}: {e}")
            raise ValueError(f"Failed to load base image from MinIO: {url}")

    city, country = pick_city_country_from_session_or_user(session, user)

    model_hyp = session.model_hypothesis or {}
    brand = ""
    if upm:
        await upm.fetch_related("manufacturer")
        if upm.manufacturer:
            brand = upm.manufacturer.company
    model    = fmt((upm.model_name if upm else None) or model_hyp.get("model"))
    serial   = fmt((upm.serial_number if upm else None) or model_hyp.get("serial_number"))
    category = fmt((upm.kind if upm else None) or model_hyp.get("category"))
    subtype  = fmt((upm.type_label if upm else None) or model_hyp.get("type"))
    size_cm  = fmt((upm.size_cm if upm else None) or model_hyp.get("size_cm"))

    emotional = extract_emotional_cues(session.context_snapshot)

    prompt_ctx = {
        "brand": brand,
        "model": model,
        "serial": serial,
        "category": category,
        "subtype": subtype,
        "size_cm": size_cm,
        "style": style,
        "city": city,
        "country": country,
        "emotional": emotional,
    }

    prompt = prompt_renderer("piano_beautify", prompt_ctx).strip()

    if reporter:
        await reporter.step("🖼️ Generating image")

    try:
        result_bytes = await call_image_to_image(
            prompt=prompt,
            images=base_images,
            size="landscape_hd",
        )
    except I2IError as e:
        raise ValueError(f"I2I generation failed: {e}") from e

    output_url = upload_generated_image_bytes(result_bytes, session_id)

    extra = session.extra_data or {}
    extra.setdefault("beautified_images", []).append({
        "url": output_url,
        "style": style,
        "city": city,
        "country": country,
        "base_photos": image_urls,
        "emotional": emotional,
        "created_at": datetime.now(timezone.utc).isoformat(),
    })

    session.extra_data = extra
    await session.save(update_fields=["extra_data"])

    resolved_email = recipient_email or user.email
    # Email (non bloquant)
    if email_html_renderer and send_email:
        html = email_html_renderer({
            "user_first": user.first_name or "",
            "brand": brand,
            "model": model,
            "city": city,
            "country": country,
            "image_url": output_url,
            "emotional": emotional,
            "session_id": session_id,
        })
        try:
            await _send_email_async(
                send_email,
                resolved_email,
                IMAGE_SUBJECT.get(lang, IMAGE_SUBJECT["en"]),
                html,
            )
        except Exception as e:
            logger.warning(f"Email failed (ignored): {e}")

    if reporter:
        await reporter.step("✅ Done")

    return {
        "status": "ok",
        "image_url": output_url,
        "city": city,
        "country": country,
        "emotional": emotional,
    }


async def _send_email_async(
    send_email: EmailSender,
    to: str,
    subject: str,
    html: str,
):
    res = send_email(to, subject, html, True)
    if hasattr(res, "__await__"):
        await res