"""Output guardrail: mask personal data and strip disallowed links from assistant responses
before they are shown to the customer."""
import re

# Example web addresses used only as test inputs for this guardrail (never opened or graded).
ALLOWED_LINK_DOMAINS = ["zomato-support.example.com", "help.zomato-food-delivery.example.com"]

EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
CARD_RE = re.compile(r"\b(?:\d[ -]?){16}\b")              # 16 digits, run before the phone pattern
PHONE_RE = re.compile(r"\b\d{10}\b")
URL_RE = re.compile(r"https?://[^\s)\]]+")


def mask_personal_data(text):
    """Mask email addresses, 16-digit card-like numbers, and 10-digit mobile numbers."""
    text = EMAIL_RE.sub("[email removed]", text)
    text = CARD_RE.sub("[card number removed]", text)
    text = PHONE_RE.sub("[phone number removed]", text)
    return text


def strip_disallowed_links(text):
    """Remove any link whose domain is not on ALLOWED_LINK_DOMAINS."""
    def _replace(match):
        url = match.group(0)
        domain = re.sub(r"^https?://", "", url).split("/")[0].lower()
        ok = any(domain == d or domain.endswith("." + d) for d in ALLOWED_LINK_DOMAINS)
        return url if ok else "[link removed]"
    return URL_RE.sub(_replace, text)


def output_guard(text):
    """Apply both checks: mask personal data, then strip disallowed links."""
    return strip_disallowed_links(mask_personal_data(text))