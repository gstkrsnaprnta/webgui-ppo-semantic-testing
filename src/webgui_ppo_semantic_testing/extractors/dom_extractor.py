"""Primary DOM extractor based on Selenium execute_script."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable
from urllib.parse import urlsplit, urlunsplit

from webgui_ppo_semantic_testing.contracts.schemas import (
    ActionableElement,
    DOMExtractionConfig,
    PageSnapshot,
)

DOM_EXTRACTION_SCRIPT = r"""
const config = arguments[0] || {};
const includeHidden = Boolean(config.includeHidden);
const maxTextLength = Number(config.maxTextLength || 160);
const maxDataAttributes = Number(config.maxDataAttributes || 12);

function normalizeText(value) {
  if (value === null || value === undefined) {
    return null;
  }
  const text = String(value).replace(/\s+/g, " ").trim();
  if (!text) {
    return null;
  }
  return text.slice(0, maxTextLength);
}

function inferRole(element, tagName, typeValue) {
  const explicitRole = normalizeText(element.getAttribute("role"));
  if (explicitRole) {
    return explicitRole.toLowerCase();
  }
  if (tagName === "a" && element.hasAttribute("href")) {
    return "link";
  }
  if (tagName === "button") {
    return "button";
  }
  if (tagName === "select") {
    return "combobox";
  }
  if (tagName === "textarea") {
    return "textbox";
  }
  if (tagName === "input") {
    if (["checkbox"].includes(typeValue)) {
      return "checkbox";
    }
    if (["radio"].includes(typeValue)) {
      return "radio";
    }
    if (["button", "submit", "reset"].includes(typeValue)) {
      return "button";
    }
    return "textbox";
  }
  return null;
}

function getDomDepth(element) {
  let depth = 0;
  let current = element;
  while (current && current.parentElement) {
    depth += 1;
    current = current.parentElement;
  }
  return depth;
}

function getDomPath(element) {
  const segments = [];
  let current = element;
  while (current && current.nodeType === Node.ELEMENT_NODE && segments.length < 12) {
    const tag = current.tagName.toLowerCase();
    const siblings = current.parentElement
      ? Array.from(current.parentElement.children).filter((child) => child.tagName === current.tagName)
      : [current];
    const index = siblings.indexOf(current) + 1;
    segments.unshift(`${tag}:nth-of-type(${index})`);
    current = current.parentElement;
  }
  return segments.join(" > ");
}

function hashString(value) {
  let hash = 5381;
  for (let index = 0; index < value.length; index += 1) {
    hash = ((hash << 5) + hash) + value.charCodeAt(index);
    hash = hash & hash;
  }
  return Math.abs(hash);
}

function getAriaLabelledByText(element) {
  const labelledBy = normalizeText(element.getAttribute("aria-labelledby"));
  if (!labelledBy) {
    return null;
  }
  const ids = labelledBy.split(/\s+/).filter(Boolean);
  const texts = ids
    .map((id) => document.getElementById(id))
    .filter(Boolean)
    .map((node) => normalizeText(node.innerText || node.textContent));
  return normalizeText(texts.filter(Boolean).join(" "));
}

function getLabelText(element) {
  const labelTexts = [];
  if (element.labels && element.labels.length) {
    Array.from(element.labels).forEach((label) => {
      const text = normalizeText(label.innerText || label.textContent);
      if (text) {
        labelTexts.push(text);
      }
    });
  }
  if (!labelTexts.length && element.id) {
    const label = document.querySelector(`label[for="${CSS.escape(element.id)}"]`);
    if (label) {
      const text = normalizeText(label.innerText || label.textContent);
      if (text) {
        labelTexts.push(text);
      }
    }
  }
  if (!labelTexts.length) {
    const parentLabel = element.closest("label");
    if (parentLabel) {
      const text = normalizeText(parentLabel.innerText || parentLabel.textContent);
      if (text) {
        labelTexts.push(text);
      }
    }
  }
  return normalizeText(Array.from(new Set(labelTexts)).join(" "));
}

function getDataAttributes(element) {
  const attributes = {};
  let count = 0;
  Array.from(element.attributes).forEach((attribute) => {
    if (!attribute.name.startsWith("data-") || count >= maxDataAttributes) {
      return;
    }
    const key = attribute.name.slice(5);
    const value = normalizeText(attribute.value);
    if (key && value) {
      attributes[key] = value;
      count += 1;
    }
  });
  return attributes;
}

function isVisible(element) {
  if (element.hidden) {
    return false;
  }
  const style = window.getComputedStyle(element);
  if (style.display === "none" || style.visibility === "hidden" || style.opacity === "0") {
    return false;
  }
  const rect = element.getBoundingClientRect();
  return rect.width > 0 && rect.height > 0;
}

function isEnabled(element) {
  if (element.hasAttribute("disabled")) {
    return false;
  }
  const ariaDisabled = normalizeText(element.getAttribute("aria-disabled"));
  return ariaDisabled !== "true";
}

function isClickable(tagName, role, typeValue, element) {
  if (element.hasAttribute("onclick")) {
    return true;
  }
  if (["a", "button", "summary", "label", "select", "textarea"].includes(tagName)) {
    return true;
  }
  if (tagName === "input" && typeValue !== "hidden") {
    return true;
  }
  return ["button", "link", "checkbox", "radio", "switch", "tab", "menuitem", "textbox", "combobox"].includes(role || "");
}

function getAccessibleName(element, tagName, typeValue) {
  const ariaLabelledBy = getAriaLabelledByText(element);
  if (ariaLabelledBy) {
    return ariaLabelledBy;
  }
  const ariaLabel = normalizeText(element.getAttribute("aria-label"));
  if (ariaLabel) {
    return ariaLabel;
  }
  const labelText = getLabelText(element);
  if (labelText) {
    return labelText;
  }
  const altText = normalizeText(element.getAttribute("alt"));
  if (altText) {
    return altText;
  }
  const titleText = normalizeText(element.getAttribute("title"));
  if (titleText) {
    return titleText;
  }
  const innerText = normalizeText(element.innerText || element.textContent);
  if (innerText) {
    return innerText;
  }
  const placeholder = normalizeText(element.getAttribute("placeholder"));
  if (placeholder) {
    return placeholder;
  }
  const nameAttr = normalizeText(element.getAttribute("name"));
  if (nameAttr) {
    return nameAttr;
  }
  if (tagName === "input" && ["button", "submit", "reset"].includes(typeValue)) {
    const value = normalizeText(element.value);
    if (value) {
      return value;
    }
  }
  return null;
}

function normalizeBounds(rect, viewportWidth, viewportHeight) {
  const safeWidth = Math.max(viewportWidth, 1);
  const safeHeight = Math.max(viewportHeight, 1);
  return {
    x: Math.max(0, Math.min(1, rect.x / safeWidth)),
    y: Math.max(0, Math.min(1, rect.y / safeHeight)),
    width: Math.max(0, Math.min(1, rect.width / safeWidth)),
    height: Math.max(0, Math.min(1, rect.height / safeHeight)),
  };
}

const selectors = [
  "a[href]",
  "button",
  "input",
  "textarea",
  "select",
  "[role='button']",
  "[role='link']",
  "[role='checkbox']",
  "[role='radio']",
  "[role='switch']",
  "[role='textbox']",
  "[role='combobox']",
  "[role='menuitem']",
  "[contenteditable='true']",
  "[tabindex]"
].join(", ");

const viewportWidth = window.innerWidth || document.documentElement.clientWidth || 1;
const viewportHeight = window.innerHeight || document.documentElement.clientHeight || 1;
const scrollTop = window.scrollY || document.documentElement.scrollTop || document.body.scrollTop || 0;
const scrollHeight = Math.max(
  document.documentElement.scrollHeight || 0,
  document.body ? document.body.scrollHeight || 0 : 0,
  viewportHeight
);
const maxScrollable = Math.max(scrollHeight - viewportHeight, 0);

const nodes = Array.from(document.querySelectorAll(selectors));
const elements = [];

nodes.forEach((element, index) => {
  if (!element.isConnected) {
    return;
  }

  const tagName = element.tagName.toLowerCase();
  const typeValue = normalizeText(element.getAttribute("type")) || "";
  if (tagName === "input" && typeValue.toLowerCase() === "hidden") {
    return;
  }

  const visible = isVisible(element);
  if (!includeHidden && !visible) {
    return;
  }

  const role = inferRole(element, tagName, typeValue.toLowerCase());
  const accessibleName = getAccessibleName(element, tagName, typeValue.toLowerCase());
  const text = normalizeText(element.innerText || element.textContent);
  const rect = element.getBoundingClientRect();
  const domPath = getDomPath(element);
  const nameAttr = normalizeText(element.getAttribute("name"));
  const idAttr = normalizeText(element.getAttribute("id"));
  const href = normalizeText(element.getAttribute("href"));
  const placeholder = normalizeText(element.getAttribute("placeholder"));
  const uidBasis = [
    tagName,
    typeValue.toLowerCase(),
    role || "",
    idAttr || "",
    nameAttr || "",
    href || "",
    accessibleName || "",
    domPath,
  ].join("|");

  elements.push({
    uid: `el_${hashString(uidBasis).toString(16)}`,
    tag: tagName,
    type: typeValue.toLowerCase() || null,
    role: role || null,
    accessible_name: accessibleName,
    text: text,
    name_attr: nameAttr,
    id_attr: idAttr,
    placeholder: placeholder,
    href: href,
    visible: visible,
    enabled: isEnabled(element),
    clickable: isClickable(tagName, role, typeValue.toLowerCase(), element),
    checked: Boolean(element.checked),
    required: Boolean(element.required) || normalizeText(element.getAttribute("aria-required")) === "true",
    bounds: normalizeBounds(rect, viewportWidth, viewportHeight),
    dom_depth: getDomDepth(element),
    data_attributes: getDataAttributes(element),
    source_index: index,
    dom_path: domPath,
  });
});

return {
  url: window.location.href,
  title: document.title || "",
  scroll_y: maxScrollable === 0 ? 0 : Math.max(0, Math.min(1, scrollTop / maxScrollable)),
  page_stats: {
    buttons: document.querySelectorAll("button, input[type='button'], input[type='submit'], input[type='reset'], [role='button']").length,
    inputs: document.querySelectorAll("input:not([type='hidden']), textarea, select, [role='textbox'], [role='combobox']").length,
    links: document.querySelectorAll("a[href], [role='link']").length,
    forms: document.querySelectorAll("form").length,
    modals: document.querySelectorAll("dialog, [role='dialog'], [aria-modal='true']").length,
    candidate_count: elements.length,
  },
  viewport: {
    width: viewportWidth,
    height: viewportHeight,
  },
  actionable_elements: elements,
};
"""


class DOMExtractionError(RuntimeError):
    """Raised when the extractor cannot produce a valid page snapshot."""


def _normalize_url(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, ""))


def build_page_fingerprint(
    *,
    url: str,
    title: str,
    scroll_y: float,
    elements: Iterable[ActionableElement],
    page_stats: dict[str, Any] | None = None,
) -> str:
    """Build a deterministic fingerprint for the current normalized page state."""

    payload = {
        "url": _normalize_url(url),
        "title": (title or "").strip(),
        "scroll_y": round(scroll_y, 3),
        "page_stats": page_stats or {},
        "elements": [
            {
                "uid": element.uid,
                "tag": element.tag,
                "type": element.type or "",
                "role": element.role or "",
                "accessible_name": element.accessible_name or "",
                "text": element.text or "",
                "name_attr": element.name_attr or "",
                "id_attr": element.id_attr or "",
                "placeholder": element.placeholder or "",
                "href": element.href or "",
                "visible": element.visible,
                "enabled": element.enabled,
                "clickable": element.clickable,
                "checked": element.checked,
                "required": element.required,
            }
            for element in elements
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class DOMExtractor:
    """Extract interactive DOM elements and normalize them into a page snapshot."""

    def __init__(self, config: DOMExtractionConfig | None = None):
        self.config = config or DOMExtractionConfig()

    def extract(
        self,
        driver: Any,
        config: DOMExtractionConfig | None = None,
    ) -> PageSnapshot:
        """Extract and normalize a page snapshot from a live Selenium driver."""

        effective_config = config or self.config
        raw_payload = self.extract_raw(driver, effective_config)

        if not isinstance(raw_payload, dict):
            raise DOMExtractionError("DOM extractor did not return an object payload")

        raw_elements = raw_payload.get("actionable_elements")
        if not isinstance(raw_elements, list):
            raise DOMExtractionError("DOM extractor payload is missing actionable_elements")

        elements = self._normalize_elements(raw_elements)
        ranked_elements = self._rank_elements(elements)[: effective_config.max_elements]

        page_stats = raw_payload.get("page_stats") if isinstance(raw_payload.get("page_stats"), dict) else {}
        viewport = raw_payload.get("viewport") if isinstance(raw_payload.get("viewport"), dict) else {}
        metadata = {
            "extractor": "execute_script_v1",
            "candidate_count_before_limit": len(elements),
            "candidate_count_after_limit": len(ranked_elements),
            "page_stats": page_stats,
            "viewport": viewport,
        }

        url = str(raw_payload.get("url") or getattr(driver, "current_url", ""))
        title = str(raw_payload.get("title") or getattr(driver, "title", ""))
        scroll_y = float(raw_payload.get("scroll_y") or 0.0)
        fingerprint = build_page_fingerprint(
            url=url,
            title=title,
            scroll_y=scroll_y,
            elements=ranked_elements,
            page_stats=page_stats,
        )

        return PageSnapshot(
            url=url,
            title=title,
            fingerprint=fingerprint,
            scroll_y=scroll_y,
            actionable_elements=ranked_elements,
            metadata=metadata,
        )

    def extract_raw(
        self,
        driver: Any,
        config: DOMExtractionConfig | None = None,
    ) -> dict[str, Any]:
        """Run the JavaScript extractor and return the raw structured payload."""

        effective_config = config or self.config
        payload = driver.execute_script(
            DOM_EXTRACTION_SCRIPT,
            {
                "includeHidden": effective_config.include_hidden,
                "maxTextLength": effective_config.max_text_length,
                "maxDataAttributes": effective_config.max_data_attributes,
            },
        )
        if not isinstance(payload, dict):
            raise DOMExtractionError("DOM extractor returned an invalid payload")
        return payload

    def _normalize_elements(self, raw_elements: list[dict[str, Any]]) -> list[ActionableElement]:
        elements: list[ActionableElement] = []
        for raw_element in raw_elements:
            if not isinstance(raw_element, dict):
                continue
            filtered = {
                key: value
                for key, value in raw_element.items()
                if key in ActionableElement.model_fields
            }
            elements.append(ActionableElement.model_validate(filtered))
        return elements

    def _rank_elements(self, elements: list[ActionableElement]) -> list[ActionableElement]:
        ranked = sorted(
            enumerate(elements),
            key=lambda pair: (-self._score_element(pair[1]), pair[0]),
        )
        return [element for _, element in ranked]

    def _score_element(self, element: ActionableElement) -> float:
        score = 0.0
        if element.visible:
            score += 40.0
        else:
            score -= 30.0

        if element.enabled:
            score += 20.0
        else:
            score -= 10.0

        if element.clickable:
            score += 15.0
        if element.accessible_name:
            score += 12.0
        if element.text:
            score += 8.0
        if element.placeholder:
            score += 6.0
        if element.role:
            score += 5.0
        if element.href:
            score += 4.0
        if element.required:
            score += 3.0
        if element.data_attributes:
            score += min(len(element.data_attributes), 5)
        if element.tag in {"input", "textarea", "select", "button", "a"}:
            score += 6.0
        score -= min(element.dom_depth, 100) / 100.0
        return score
