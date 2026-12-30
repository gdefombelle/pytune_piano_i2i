import sys
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch


def load_service():
    session = NS(extra_data={"resolved_city_country": {"city": "Paris", "country": "France"}},
                 image_urls=["example"], model_hypothesis={"model": "<C3>"}, context_snapshot={},
                 save=AsyncMock())
    models = Mock(PianoIdentificationSession=NS(get_or_none=AsyncMock(return_value=session)))
    piano = NS(manufacturer=NS(company="A & B"), fetch_related=AsyncMock(), model_name=None,
               serial_number=None, kind=None, type_label=None, size_cm=None)
    with patch.dict(sys.modules, {
        "pytune_llm.i2i_client": Mock(call_image_to_image=AsyncMock(return_value=b"test")),
        "pytune_data": NS(db=NS(ensure_db_initialized=lambda f: f)), "pytune_data.models": models,
        "pytune_data.piano_data_service": NS(get_upm_by_session=AsyncMock(return_value=piano)),
        "pytune_data.minio_utils": Mock(upload_generated_image_bytes=lambda *_: "https://example.org/image"),
        "pytune_helpers_images.exif_gps": Mock(), "simple_logger.logger": Mock(),
    }):
        path = Path(__file__).parents[1] / "pytune_piano_i2i/beautify_service.py"
        spec = spec_from_file_location("beautify", path)
        service = module_from_spec(spec)
        spec.loader.exec_module(service)
        return service


class SubjectTest(unittest.IsolatedAsyncioTestCase):
    async def test_optional_lang(self):
        service = load_service()
        for options in ({}, {"lang": "fr"}, {"lang": "en"}, {"lang": "de"}):
            send = AsyncMock()
            await service.run_piano_beautify_tasks("1", NS(id=5, email="a@example.org", first_name=None),
                                                   prompt_renderer=lambda *_: "test", email_html_renderer=lambda _: "html",
                                                   send_email=send, **options)
            expected = ("🎁 L’image de votre piano sublimée par PyTune" if options.get("lang") == "fr"
                        else "🎁 Your Piano Image, Sublimed by PyTune")
            send.assert_awaited_once_with("a@example.org", expected, "html", True)
