from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple, Callable
from datetime import datetime, timezone

from pytune_llm.i2i_client import I2IError, call_image_to_image
from pytune_data import db
from pytune_data.minio_utils import upload_generated_image_bytes
from pytune_data.models import PianoIdentificationSession, User, UserPianoModel
from pytune_data.piano_data_service import get_upm_by_session

# utilitaires EXIF/geo que tu as déjà
from pytune_helpers_images.exif_gps import (
    extract_gps_from_exifread,
    get_city_country_from_image,
    reverse_geocode_from_gps,
)


# petit logger maison (ou remplace par ton simple_logger)
try:
    from simple_logger.logger import get_logger
    logger = get_logger("pytune_piano.beautify")
except Exception:  # fallback silencieux si pas dispo
    import logging
    logger = logging.getLogger("pytune_piano.beautify")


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
    session: PianoIdentificationSession, user: User
) -> Tuple[Optional[str], Optional[str]]:
    """
    Priorité:
      1) session.extra_data.resolved_city_country (cache)
      2) session.photo_metadata -> GPS -> reverse
      3) image_urls -> relecture EXIF (si dispo)
      4) profil user
    """
    # 0) cache éventuel
    extra: Dict[str, Any] = getattr(session, "extra_data", None) or {}
    cached = (extra.get("resolved_city_country") or {})
    if cached.get("city") or cached.get("country"):
        return cached.get("city"), cached.get("country")

    # 4) fallback profil user
    default_city = None
    default_country = None
    if getattr(user, "location_details", None):
        default_city = user.location_details.get("city") or user.location_details.get("town")
        default_country = user.location_details.get("country")
    default_city = default_city or getattr(user, "city", None)
    default_country = default_country or getattr(user, "country", None)

    # 2) EXIF stockés en DB (recommandé)
    photo_metadata_list: List[Dict[str, Any]] = getattr(session, "photo_metadata", None) or []
    for meta in photo_metadata_list:
        gps = extract_gps_from_exifread(meta or {})
        if gps:
            # ⚠️ extract_gps_from_exifread(meta) renvoie typiquement {"latitude": ..., "longitude": ...}
            lat = gps.get("latitude") or gps.get("lat")
            lon = gps.get("longitude") or gps.get("lon")
            if lat is not None and lon is not None:
                city, country = reverse_geocode_from_gps(lat, lon)
                if city or country:
                    extra["resolved_city_country"] = {"city": city, "country": country, "source": "session.photo_metadata"}
                    session.extra_data = extra
                    return city, country

    # 3) relecture image si EXIF présents dans le fichier
    photo_urls: List[str] = getattr(session, "image_urls", None) or []
    for url in photo_urls:
        try:
            city, country = get_city_country_from_image(url, default_city, default_country)
            if city or country:
                extra["resolved_city_country"] = {"city": city, "country": country, "source": "image_exif"}
                session.extra_data = extra
                return city, country
        except Exception as e:
            logger.warning(f"EXIF read failed for {url}: {e}")

    # fallback final
    extra["resolved_city_country"] = {"city": default_city, "country": default_country, "source": "user_profile"}
    session.extra_data = extra
    return default_city, default_country


# --------- Dépendances injectables (pour découpler du service web) ---------

PromptRenderer = Callable[[str, Dict[str, Any]], str]
# signature: render_prompt_template(agent_name, context) -> str

EmailSender = Callable[[str, str, str, bool], None]
# signature: send_email(to_email, subject, body, is_html)


@db.ensure_db_initialized
async def run_piano_beautify_tasks(
    session_id: str,
    user: User,
    style: str = "nocturne romantique",
    prompt_renderer: PromptRenderer | None = None,
    email_html_renderer: Callable[[Dict[str, Any]], str] | None = None,
    send_email: EmailSender | None = None,
    reporter=None,
) -> Dict[str, Any]:
    """
    Service principal — AUCUN import depuis FastAPI ici.
    - prompt_renderer: fonction pour construire le prompt (ex: ton render_prompt_template)
    - email_html_renderer: fonction qui rend l’HTML de l’email (template jinja chargé côté app)
    - send_email: fonction d’envoi (wrapper de ton EmailService), pour rester agnostique.

    Si tu ne passes pas ces 3 fonctions, on fait le minimum vital sans email.
    """
    session: Optional[PianoIdentificationSession] = await PianoIdentificationSession.get_or_none(id=session_id)
    if not session:
        raise ValueError("Session not found")

    # UPM si disponible
    upm: Optional[UserPianoModel] = await get_upm_by_session(session_id, user.id)

    # images
    image_urls: List[str] = getattr(session, "image_urls", None) or []
    if not image_urls:
        raise ValueError("No photos in session")

    # localisation
    city, country = pick_city_country_from_session_or_user(session, user)

    # métadonnées piano
    model_hyp = getattr(session, "model_hypothesis", None) or {}
    brand    = fmt((getattr(getattr(upm, "manufacturer", None), "name", None) if upm else None) or model_hyp.get("brand"))
    model    = fmt((getattr(upm, "model_name", None) if upm else None) or model_hyp.get("model"))
    serial   = fmt((getattr(upm, "serial_number", None) if upm else None) or model_hyp.get("serial_number"))
    category = fmt((getattr(upm, "kind", None) if upm else None) or model_hyp.get("category"))
    subtype  = fmt((getattr(upm, "type_label", None) if upm else None) or model_hyp.get("type"))
    size_cm  = fmt((getattr(upm, "size_cm", None) if upm else None) or model_hyp.get("size_cm"))

    # indices émotionnels
    emotional = extract_emotional_cues(getattr(session, "context_snapshot", None))

    # prompt (via injection)
    prompt_ctx = {
        "brand": brand, "model": model, "serial": serial,
        "category": category, "subtype": subtype, "size_cm": size_cm,
        "style": style, "city": city, "country": country,
        "emotional": emotional
    }

    if not prompt_renderer:
        raise RuntimeError("No prompt_renderer provided. Please inject your Jinja-based renderer.")
    prompt = prompt_renderer("piano_beautify", prompt_ctx).strip()

    if reporter:
        await reporter.step("🖼️ Generating image (i2i)")

    # génération image (i2i)
    try:
        result_bytes = await call_image_to_image(
            prompt=prompt,
            image_urls=image_urls,
            size="landscape_hd"
        )
    except I2IError as e:
        raise ValueError(f"I2I generation failed: {e}")

    # Upload MinIO
    output_url = upload_generated_image_bytes(result_bytes, session_id)

    # Sauvegarde session.extra_data
    extra = getattr(session, "extra_data", {}) or {}
    beautified = extra.get("beautified_images", [])
    beautified.append({
        "url": output_url,
        "style": style,
        "city": city,
        "country": country,
        "base_photos": image_urls,
        "emotional": emotional,
        "created_at": datetime.now(timezone.utc).isoformat()
    })
    extra["beautified_images"] = beautified
    session.extra_data = extra
    # ⚠️ Tortoise : mettre à jour uniquement le champ modifié
    await session.save(update_fields=["extra_data"])

    # Email (si les fonctions sont injectées)
    if email_html_renderer and send_email:
        email_html = email_html_renderer({
            "user_first": user.first_name or "",
            "brand": brand, "model": model,
            "city": city, "country": country,
            "image_url": output_url,
            "emotional": emotional,
            "session_id": session_id
        })
        try:
            await _send_email_async(send_email,
                                    to=user.email,
                                    subject="🎁 Your Piano Image, Sublimed by PyTune",
                                    html=email_html)
            await _send_email_async(send_email,
                                    to="gabriel.de.fombelle@gmail.com",
                                    subject="[ADMIN COPY] 🎁 Sublimed Piano Image Sent",
                                    html=email_html)
        except Exception as e:
            logger.warning(f"Email sending failed (non-blocking): {e}")

    if reporter:
        await reporter.step("✅ Done")

    return {
        "status": "ok",
        "image_url": output_url,
        "city": city,
        "country": country,
        "emotional": emotional
    }


async def _send_email_async(send_email: EmailSender, to: str, subject: str, html: str):
    """
    Le `send_email` injecté peut être sync ou async : on standardise ici.
    Signature attendue : send_email(to_email, subject, body, is_html)
    """
    res = send_email(to, subject, html, True)
    if hasattr(res, "__await__"):
        await res  # si c'est une coroutine
