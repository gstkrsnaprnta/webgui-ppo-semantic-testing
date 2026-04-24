from __future__ import annotations

from webgui_ppo_semantic_testing.contracts.schemas import ActionableElement, DOMExtractionConfig
from webgui_ppo_semantic_testing.extractors.dom_extractor import DOMExtractor, build_page_fingerprint


class FakeDOMDriver:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def execute_script(self, script: str, config: dict[str, object]):
        self.calls.append((script, config))
        return self.payload


def test_build_page_fingerprint_is_deterministic() -> None:
    elements = [
        ActionableElement(
            uid="el_1",
            tag="button",
            accessible_name="Login",
            text="Login",
            clickable=True,
        )
    ]

    fingerprint_a = build_page_fingerprint(
        url="https://example.com/login#fragment",
        title="Login",
        scroll_y=0.0,
        elements=elements,
        page_stats={"buttons": 1},
    )
    fingerprint_b = build_page_fingerprint(
        url="https://example.com/login",
        title="Login",
        scroll_y=0.0,
        elements=elements,
        page_stats={"buttons": 1},
    )

    assert fingerprint_a == fingerprint_b


def test_extract_normalizes_and_limits_ranked_elements() -> None:
    payload = {
        "url": "https://example.com/login",
        "title": "Login",
        "scroll_y": 0.0,
        "page_stats": {"buttons": 2, "inputs": 1, "candidate_count": 3},
        "viewport": {"width": 1440, "height": 900},
        "actionable_elements": [
            {
                "uid": "el_hidden",
                "tag": "button",
                "accessible_name": "Cancel",
                "text": "Cancel",
                "visible": False,
                "enabled": True,
                "clickable": True,
                "bounds": {"x": 0.2, "y": 0.2, "width": 0.1, "height": 0.1},
                "dom_depth": 5,
                "data_attributes": {},
            },
            {
                "uid": "el_email",
                "tag": "input",
                "type": "email",
                "role": "textbox",
                "accessible_name": "Email Address",
                "placeholder": "you@example.com",
                "visible": True,
                "enabled": True,
                "clickable": True,
                "required": True,
                "bounds": {"x": 0.1, "y": 0.1, "width": 0.3, "height": 0.08},
                "dom_depth": 3,
                "data_attributes": {"testid": "email"},
            },
            {
                "uid": "el_submit",
                "tag": "button",
                "accessible_name": "Sign In",
                "text": "Sign In",
                "visible": True,
                "enabled": True,
                "clickable": True,
                "bounds": {"x": 0.2, "y": 0.25, "width": 0.1, "height": 0.08},
                "dom_depth": 4,
                "data_attributes": {},
            },
        ],
    }
    driver = FakeDOMDriver(payload)
    extractor = DOMExtractor(DOMExtractionConfig(max_elements=2))

    snapshot = extractor.extract(driver)

    assert snapshot.url == "https://example.com/login"
    assert snapshot.metadata["candidate_count_before_limit"] == 3
    assert snapshot.metadata["candidate_count_after_limit"] == 2
    assert [element.uid for element in snapshot.actionable_elements] == ["el_email", "el_submit"]
    assert snapshot.fingerprint
    assert driver.calls[0][1]["includeHidden"] is False


def test_extract_raw_raises_when_payload_is_invalid() -> None:
    extractor = DOMExtractor()
    driver = FakeDOMDriver(["not", "a", "mapping"])

    try:
        extractor.extract(driver)
    except Exception as exc:
        assert "payload" in str(exc).lower()
    else:  # pragma: no cover - test should not pass silently
        raise AssertionError("expected extraction failure for invalid payload")
