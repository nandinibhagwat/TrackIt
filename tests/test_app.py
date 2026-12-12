"""The AI services are replaced by stand-ins; MongoDB is real (see TEST_MONGO_URI)."""
import json
import os
import re
import sys
from datetime import datetime, timedelta
from html import unescape
from pathlib import Path

import httpx
import pytest
import requests
from groq import Groq
from twilio.request_validator import RequestValidator

MONGO = os.environ.get("TEST_MONGO_URI", "mongodb://localhost:27017")
TOKEN, KEY = "test-twilio-token", "test-api-key"
os.environ.update(
    GROQ_API_KEY="unused", HUGGINGFACE_API_KEY="unused", MONGO_URI=MONGO,
    TWILIO_AUTH_TOKEN=TOKEN, TRACKIT_API_KEY=KEY,
)
sys.path.insert(0, str(Path(__file__).parent.parent))
import app as trackit  # noqa: E402

ASHA, BEN = "whatsapp:+15550000001", "whatsapp:+15550000002"
# Its own database, so that running the tests never touches real expenses.
test_db = trackit.MongoDBClient(MONGO, "trackit_test", "expenses")


def fake_llm(prompt, model=None):
    found = re.search(r'Message: "(.*)"\s*$', prompt, re.S)
    message = found.group(1) if found else ""
    if "Please carefully review" in prompt:
        return message
    if "Classify the intent" in prompt:
        return "delete" if "delete" in message else "query" if "show" in message else "add"
    if "Extract all expense" in prompt:
        return json.dumps([{"amount": "Rs 250", "item": "groceries", "date": "yesterday"}])
    if "Extract query" in prompt:
        return json.dumps({"items": ["all"]})
    return json.dumps({"expense_id": message.split()[-1]})


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(trackit.tracker, "db", test_db)
    monkeypatch.setattr(trackit.llm_client, "get_response", fake_llm)
    monkeypatch.setattr(
        trackit.hf_client, "sentence_similarity",
        lambda **_: [float(c == "Groceries") for c in trackit.canonical_categories],
    )
    test_db.collection.delete_many({})
    return trackit.app.test_client()


def ask(client, message, user="asha", **headers):
    headers = headers or {"X-API-Key": KEY}
    return client.post("/process_command", json={"message": message, "user_id": user}, headers=headers)


def whatsapp(client, body, sender=ASHA, token=TOKEN, signed=None, url="http://localhost/whatsapp", headers=None, **extra):
    form = {"Body": body, "From": sender, **extra}
    signature = RequestValidator(token).compute_signature(url, signed or form)
    return client.post("/whatsapp", data=form, headers={"X-Twilio-Signature": signature, **(headers or {})})


def test_expenses_are_added_listed_and_deleted_per_user(client):
    added = ask(client, "spent 250 rs on groceries yesterday").get_json()["response"]
    yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    assert f"Rs 250.0 for groceries on {yesterday}" in added
    expense = re.search(r"ID: (\w+)", added).group(1)

    assert "Category: Groceries" in ask(client, "show all").get_json()["response"]
    assert ask(client, "show all", "ben").get_json()["response"] == "Total: Rs 0"
    assert "not found" in ask(client, f"delete expense {expense}", "ben").get_json()["response"]
    assert "deleted" in ask(client, f"delete expense {expense}").get_json()["response"]


def test_expenses_are_still_recorded_when_the_ai_is_down(client, monkeypatch):
    def down(*_, **__):
        raise RuntimeError("AI offline")

    monkeypatch.setattr(trackit.llm_client, "get_response", down)
    monkeypatch.setattr(trackit.hf_client, "sentence_similarity", down)
    assert "Rs 50.0 for coffee" in ask(client, "spent fifty rs on coffee").get_json()["response"]
    assert "Coffee Shops" in ask(client, "show all").get_json()["response"]


@pytest.mark.parametrize("headers", [{"X-Other": "1"}, {"X-API-Key": ""}, {"X-API-Key": "wrong"}, {"X-API-Key": "\xe9"}])
def test_the_api_refuses_callers_without_the_key(client, headers):
    assert ask(client, "spent 250 on groceries", **headers).status_code == 403
    assert test_db.find({}) == []


def test_whatsapp_messages_signed_by_twilio_are_answered(client):
    assert whatsapp(client, "spent 250 on groceries").status_code == 200
    reply = unescape(whatsapp(client, "show all").get_data(as_text=True))
    assert "<Response><Message>" in reply and "Total: Rs 250.0" in reply
    assert "Total: Rs 0" in whatsapp(client, "show all", BEN).get_data(as_text=True)


def test_the_signature_is_checked_against_the_public_address(client):
    behind_ngrok = {"X-Forwarded-Proto": "https", "X-Forwarded-Host": "example.ngrok.app"}
    public = "https://example.ngrok.app/whatsapp"
    assert whatsapp(client, "show all", url=public, headers=behind_ngrok).status_code == 200
    assert whatsapp(client, "show all", url="https://other.example/whatsapp", headers=behind_ngrok).status_code == 403


def test_forged_whatsapp_messages_are_refused(client):
    assert client.post("/whatsapp", data={"Body": "show all", "From": ASHA}).status_code == 403
    assert whatsapp(client, "show all", token="another-account").status_code == 403
    # A signature Ben received for his own message does not work for Asha's number or other text.
    own = {"Body": "show all", "From": BEN}
    assert whatsapp(client, "show all", ASHA, signed=own).status_code == 403
    assert whatsapp(client, "spent 250 on groceries", BEN, signed=own).status_code == 403
    assert test_db.find({}) == []


def test_nothing_is_allowed_until_the_secrets_are_set(client, monkeypatch):
    monkeypatch.setattr(trackit, "TWILIO_AUTH_TOKEN", "")
    monkeypatch.setattr(trackit, "TRACKIT_API_KEY", "")
    assert whatsapp(client, "show all", token="").status_code == 403
    assert ask(client, "show all", **{"X-API-Key": ""}).status_code == 403


MEDIA = "https://api.twilio.com/2010-04-01/Accounts/AC1/Messages/MM1/Media/ME1"
VOICE = {"MediaUrl0": MEDIA, "MediaContentType0": "audio/ogg; codecs=opus", "AccountSid": "AC1"}


@pytest.fixture
def voice(monkeypatch):
    """Twilio's download and Groq's server are stand-ins; the Groq library is real."""
    seen = {"downloads": [], "groq": [], "status": 200, "text": " spent 250 rs on groceries yesterday "}

    def download(url, auth=None, timeout=None):
        seen["downloads"].append((url, auth))
        response = requests.Response()
        response.status_code, response._content = seen["status"], b"OggS-recording"
        return response

    def transcribe(request):
        seen["groq"].append((request.url.path, request.read()))
        return httpx.Response(200, json={"text": seen["text"]})

    monkeypatch.setattr(trackit.requests, "get", download)
    monkeypatch.setattr(
        trackit.llm_client, "client",
        Groq(api_key="unused", http_client=httpx.Client(transport=httpx.MockTransport(transcribe))),
    )
    return seen


def test_a_voice_note_is_recorded_as_an_expense(client, voice):
    reply = whatsapp(client, "", **VOICE).get_data(as_text=True)
    assert "Rs 250.0 for groceries" in reply
    assert voice["downloads"] == [(MEDIA, ("AC1", TOKEN))]
    path, body = voice["groq"][0]
    assert path.endswith("/audio/transcriptions") and b"OggS-recording" in body


@pytest.mark.parametrize("problem", [{"status": 404}, {"text": "  "}])
def test_a_voice_note_that_cannot_be_read_gets_a_clear_reply(client, voice, problem):
    voice.update(problem)
    assert "couldn't understand that voice note" in unescape(whatsapp(client, "", **VOICE).get_data(as_text=True))
    assert test_db.find({}) == []


@pytest.mark.parametrize("url", ["https://example.com/a.ogg", "http://api.twilio.com/a.ogg", "https://nottwilio.com/a.ogg"])
def test_the_twilio_token_is_only_sent_to_twilio(client, voice, url):
    assert "couldn't understand" in unescape(whatsapp(client, "", **{**VOICE, "MediaUrl0": url}).get_data(as_text=True))
    assert voice["downloads"] == []
