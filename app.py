import os
import re
import urllib.parse
from typing import Dict, List, Optional, Tuple

import requests
import streamlit as st
from groq import Groq

st.set_page_config(
    page_title="LinkedIn Post Agent",
    page_icon="💼",
    layout="centered",
)

LINKEDIN_AUTH_URL = "https://www.linkedin.com/oauth/v2/authorization"
LINKEDIN_TOKEN_URL = "https://www.linkedin.com/oauth/v2/accessToken"
LINKEDIN_USERINFO_URL = "https://api.linkedin.com/v2/userinfo"
LINKEDIN_POSTS_URL = "https://api.linkedin.com/rest/posts"
LINKEDIN_API_VERSION = "202610"
GROQ_MODEL = "openai/gpt-oss-120b"
MAX_CHUNK_CHARS = 2950

SYSTEM_PROMPT = """You are an expert LinkedIn SEO and inbound lead-generation copywriter.
When given a topic, write a high-performing LinkedIn post that follows this exact structure:
1. Strong 2-line keyword-rich hook at the top to stop the scroll and boost searchability.
2. Scannable practical insights with short paragraphs, crisp takeaways, and clear structure (avoid walls of text).
3. A low-friction comment or DM call-to-action (CTA) that invites natural engagement without sounding pushy.
4. 3 to 5 relevant, targeted hashtags at the very end.

Write in plain text or standard Markdown without code fences around the whole post. Keep the tone sharp, authoritative, helpful, and human."""


def clean_ascii_secret(value: Optional[str]) -> str:
    """Strip accidental non-ASCII characters (ord(ch) < 128) to prevent ASCII header encoding errors."""
    if not value:
        return ""
    return "".join(ch for ch in str(value).strip() if ord(ch) < 128)


def get_config() -> Dict[str, str]:
    """Read secrets strictly from st.secrets with os.environ fallback and ASCII sanitization."""
    keys = [
        "GROQ_API_KEY",
        "LINKEDIN_CLIENT_ID",
        "LINKEDIN_CLIENT_SECRET",
        "LINKEDIN_REDIRECT_URI",
    ]
    config: Dict[str, str] = {}
    for key in keys:
        raw_val: Optional[str] = None
        try:
            if key in st.secrets:
                raw_val = st.secrets[key]
        except Exception:
            raw_val = None
        if not raw_val:
            raw_val = os.environ.get(key, "")
        config[key] = clean_ascii_secret(raw_val)
    return config


def _map_char_range(text: str, start_upper: int, start_lower: int, start_digit: Optional[int] = None) -> str:
    result: List[str] = []
    for ch in text:
        code = ord(ch)
        if 65 <= code <= 90:
            result.append(chr(start_upper + (code - 65)))
        elif 97 <= code <= 122:
            result.append(chr(start_lower + (code - 97)))
        elif start_digit is not None and 48 <= code <= 57:
            result.append(chr(start_digit + (code - 48)))
        else:
            result.append(ch)
    return "".join(result)


def to_sans_bold(text: str) -> str:
    """Convert ASCII alphanumerics to Unicode Mathematical Sans-Serif Bold (0x1D5D4 / 0x1D5EE / 0x1D7EC)."""
    return _map_char_range(text, 0x1D5D4, 0x1D5EE, 0x1D7EC)


def to_sans_italic(text: str) -> str:
    """Convert ASCII letters to Unicode Mathematical Sans-Serif Italic (0x1D608 / 0x1D622)."""
    return _map_char_range(text, 0x1D608, 0x1D622, None)


def to_sans_bold_italic(text: str) -> str:
    """Convert ASCII letters to Unicode Mathematical Sans-Serif Bold Italic (0x1D63C / 0x1D656)."""
    return _map_char_range(text, 0x1D63C, 0x1D656, None)


def format_for_linkedin(text: str) -> str:
    """Convert Markdown/slash formatting into LinkedIn-compatible Unicode text."""
    if not text:
        return ""

    # Remove fenced code blocks (```...```) and horizontal rules (---, ***, ___)
    cleaned = re.sub(r"```[a-zA-Z0-9_-]*\n([\s\S]*?)```", r"\1", text)
    cleaned = re.sub(r"^\s*(?:[-*_]){3,}\s*$", "", cleaned, flags=re.MULTILINE)

    # Protect https:// URLs while converting //highlighted// tokens
    url_tokens: Dict[str, str] = {}

    def _protect_url(match: re.Match) -> str:
        token = f"__LINKEDINURLTOKEN{len(url_tokens)}__"
        url_tokens[token] = match.group(0)
        return token

    cleaned = re.sub(r"https?://[^\s<>\"]+", _protect_url, cleaned)

    # Convert # headings to Unicode Sans-Serif Bold
    cleaned = re.sub(
        r"^\s{0,3}#{1,6}\s+(.+?)\s*$",
        lambda m: to_sans_bold(m.group(1).strip()),
        cleaned,
        flags=re.MULTILINE,
    )

    # Convert ***bold italic*** before **bold** and *italic*
    cleaned = re.sub(
        r"\*\*\*([^\*\n]+?)\*\*\*",
        lambda m: to_sans_bold_italic(m.group(1).strip()),
        cleaned,
    )

    # Convert **bold**, __bold__, and //highlighted// to Unicode Sans-Serif Bold
    cleaned = re.sub(
        r"\*\*([^\*\n]+?)\*\*",
        lambda m: to_sans_bold(m.group(1).strip()),
        cleaned,
    )
    cleaned = re.sub(
        r"__([^_\n]+?)__",
        lambda m: to_sans_bold(m.group(1).strip()),
        cleaned,
    )
    cleaned = re.sub(
        r"//([^/\n]+?)//",
        lambda m: to_sans_bold(m.group(1).strip()),
        cleaned,
    )

    # Convert *italic* and _italic_ to Unicode Sans-Serif Italic
    cleaned = re.sub(
        r"(?<!\*)\*([^\*\n]+?)\*(?!\*)",
        lambda m: to_sans_italic(m.group(1).strip()),
        cleaned,
    )
    cleaned = re.sub(
        r"(?<!_)_([^_\n]+?)_(?!_)",
        lambda m: to_sans_italic(m.group(1).strip()),
        cleaned,
    )

    # Convert Markdown bullets (- or *) at start of line into clean '• ' bullets
    cleaned = re.sub(r"^\s*[-*]\s+", "• ", cleaned, flags=re.MULTILINE)

    # Restore protected URLs
    for token, original_url in url_tokens.items():
        cleaned = cleaned.replace(token, original_url)

    # Collapse excessive blank lines while preserving intentional spacing
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def split_into_linkedin_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS) -> List[str]:
    """Split text cleanly along paragraph/sentence boundaries at <= max_chars per chunk."""
    normalized = text.strip()
    if not normalized:
        return []
    if len(normalized) <= max_chars:
        return [normalized]

    # Reserve room for a "(1/N) " prefix so total length stays <= max_chars
    reserve = 12
    target_len = max(200, max_chars - reserve)

    paragraphs = normalized.split("\n\n")
    raw_chunks: List[str] = []
    current = ""

    def _split_long_block(block: str) -> List[str]:
        parts: List[str] = []
        sentences = re.split(r"(?<=[.!?।])\s+", block)
        buf = ""
        for sent in sentences:
            if len(sent) > target_len:
                if buf:
                    parts.append(buf.strip())
                    buf = ""
                for idx in range(0, len(sent), target_len):
                    parts.append(sent[idx : idx + target_len].strip())
                continue
            candidate = f"{buf} {sent}".strip() if buf else sent
            if len(candidate) <= target_len:
                buf = candidate
            else:
                if buf:
                    parts.append(buf.strip())
                buf = sent
        if buf:
            parts.append(buf.strip())
        return parts

    for para in paragraphs:
        para_parts = [para] if len(para) <= target_len else _split_long_block(para)
        for part in para_parts:
            candidate = f"{current}\n\n{part}".strip() if current else part
            if len(candidate) <= target_len:
                current = candidate
            else:
                if current:
                    raw_chunks.append(current)
                current = part

    if current:
        raw_chunks.append(current)

    total = len(raw_chunks)
    if total == 1:
        return raw_chunks

    labeled_chunks: List[str] = []
    for idx, chunk in enumerate(raw_chunks, start=1):
        prefix = f"({idx}/{total}) "
        labeled = f"{prefix}{chunk}"
        if len(labeled) > max_chars:
            labeled = labeled[:max_chars].rstrip()
        labeled_chunks.append(labeled)
    return labeled_chunks


def build_linkedin_auth_url(client_id: str, redirect_uri: str, state: str = "linkedin_post_agent") -> str:
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "state": state,
        "scope": "openid profile w_member_social",
    }
    return f"{LINKEDIN_AUTH_URL}?{urllib.parse.urlencode(params)}"


def exchange_code_for_token(
    code: str, client_id: str, client_secret: str, redirect_uri: str
) -> Tuple[Optional[Dict], Optional[str]]:
    payload = {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": redirect_uri,
        "client_id": client_id,
        "client_secret": client_secret,
    }
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    resp = requests.post(LINKEDIN_TOKEN_URL, data=payload, headers=headers, timeout=30)
    if resp.status_code != 200:
        return None, f"Token exchange failed (HTTP {resp.status_code}): {resp.text}"
    return resp.json(), None


def fetch_linkedin_userinfo(access_token: str) -> Tuple[Optional[Dict], Optional[str]]:
    headers = {
        "Authorization": f"Bearer {access_token}",
        "X-Restli-Protocol-Version": "2.0.0",
    }
    resp = requests.get(LINKEDIN_USERINFO_URL, headers=headers, timeout=30)
    if resp.status_code != 200:
        return None, f"Failed to fetch userinfo (HTTP {resp.status_code}): {resp.text}"
    return resp.json(), None


def publish_single_linkedin_post(
    access_token: str, author_urn: str, commentary: str
) -> Tuple[bool, str]:
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
        "X-Restli-Protocol-Version": "2.0.0",
        "Linkedin-Version": LINKEDIN_API_VERSION,
    }
    payload = {
        "author": author_urn,
        "commentary": commentary,
        "visibility": "PUBLIC",
        "distribution": {
            "feedDistribution": "MAIN_FEED",
            "targetEntities": [],
            "thirdPartyDistributionChannels": [],
        },
        "lifecycleState": "PUBLISHED",
        "isReshareDisabledByAuthor": False,
    }
    resp = requests.post(LINKEDIN_POSTS_URL, json=payload, headers=headers, timeout=30)
    if 200 <= resp.status_code < 300:
        post_id = resp.headers.get("x-restli-id", "Published")
        return True, f"HTTP {resp.status_code} | Post ID: {post_id}"
    return False, f"HTTP {resp.status_code} | Response: {resp.text}"


def generate_post_with_groq(api_key: str, topic: str) -> Tuple[Optional[str], Optional[str]]:
    try:
        client = Groq(api_key=api_key)
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Write a high-converting LinkedIn post about: {topic.strip()}",
                },
            ],
            temperature=0.7,
        )
        raw_content = completion.choices[0].message.content or ""
        formatted = format_for_linkedin(raw_content)
        return formatted, None
    except Exception as exc:
        return None, f"Groq generation error: {exc}"


def init_session_state() -> None:
    defaults = {
        "li_connected": False,
        "li_access_token": "",
        "li_sub": "",
        "li_author_urn": "",
        "li_name": "",
        "draft_post": "",
        "auth_error": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def handle_oauth_callback(config: Dict[str, str]) -> None:
    code = st.query_params.get("code")
    oauth_error = st.query_params.get("error")

    if oauth_error:
        desc = st.query_params.get("error_description", oauth_error)
        st.session_state.auth_error = f"LinkedIn OAuth error: {desc}"
        st.query_params.clear()
        st.rerun()

    if code and not st.session_state.li_connected:
        if not config["LINKEDIN_CLIENT_ID"] or not config["LINKEDIN_CLIENT_SECRET"] or not config["LINKEDIN_REDIRECT_URI"]:
            st.session_state.auth_error = (
                "Missing LINKEDIN_CLIENT_ID, LINKEDIN_CLIENT_SECRET, or LINKEDIN_REDIRECT_URI in configuration."
            )
            st.query_params.clear()
            st.rerun()

        token_data, token_err = exchange_code_for_token(
            code=code,
            client_id=config["LINKEDIN_CLIENT_ID"],
            client_secret=config["LINKEDIN_CLIENT_SECRET"],
            redirect_uri=config["LINKEDIN_REDIRECT_URI"],
        )
        if token_err or not token_data:
            st.session_state.auth_error = token_err or "Failed to retrieve LinkedIn access token."
            st.query_params.clear()
            st.rerun()

        access_token = clean_ascii_secret(token_data.get("access_token", ""))
        userinfo, info_err = fetch_linkedin_userinfo(access_token)
        if info_err or not userinfo:
            st.session_state.auth_error = info_err or "Failed to load LinkedIn profile details."
            st.query_params.clear()
            st.rerun()

        sub = clean_ascii_secret(userinfo.get("sub", ""))
        name = (
            userinfo.get("name")
            or f"{userinfo.get('given_name', '')} {userinfo.get('family_name', '')}".strip()
            or "LinkedIn Member"
        )
        if not sub:
            st.session_state.auth_error = "LinkedIn userinfo response did not include a 'sub' identifier."
            st.query_params.clear()
            st.rerun()

        st.session_state.li_connected = True
        st.session_state.li_access_token = access_token
        st.session_state.li_sub = sub
        st.session_state.li_author_urn = f"urn:li:person:{sub}"
        st.session_state.li_name = name
        st.session_state.auth_error = ""
        st.query_params.clear()
        st.rerun()


def render_top_connection_bar(config: Dict[str, str]) -> None:
    if st.session_state.auth_error:
        st.error(st.session_state.auth_error)

    if not st.session_state.li_connected:
        has_li_cfg = bool(
            config["LINKEDIN_CLIENT_ID"] and config["LINKEDIN_REDIRECT_URI"]
        )
        if has_li_cfg:
            auth_url = build_linkedin_auth_url(
                client_id=config["LINKEDIN_CLIENT_ID"],
                redirect_uri=config["LINKEDIN_REDIRECT_URI"],
            )
            st.link_button(
                "Connect LinkedIn (Sign in with Google)",
                url=auth_url,
                use_container_width=True,
                type="primary",
            )
            st.caption(
                'You can choose **"Sign in with Google"** on LinkedIn\'s login screen.'
            )
        else:
            st.button(
                "Connect LinkedIn (Sign in with Google)",
                use_container_width=True,
                disabled=True,
            )
            st.caption(
                'LinkedIn OAuth secrets are not configured yet. You can choose **"Sign in with Google"** on LinkedIn\'s login screen once configured.'
            )
    else:
        col_status, col_action = st.columns([4, 1], vertical_alignment="center")
        with col_status:
            st.success(f"Connected to LinkedIn as {st.session_state.li_name}")
        with col_action:
            if st.button("Disconnect", use_container_width=True):
                st.session_state.li_connected = False
                st.session_state.li_access_token = ""
                st.session_state.li_sub = ""
                st.session_state.li_author_urn = ""
                st.session_state.li_name = ""
                st.rerun()


def main() -> None:
    init_session_state()
    config = get_config()
    handle_oauth_callback(config)

    st.title("LinkedIn Post Agent")
    render_top_connection_bar(config)

    st.divider()

    topic = st.text_input(
        "Enter your topic",
        placeholder="e.g., How AI agents automate B2B outbound without sounding robotic",
    )

    if st.button("Generate LinkedIn Post", type="primary", use_container_width=True):
        if not topic.strip():
            st.warning("Please enter a topic first.")
        elif not config["GROQ_API_KEY"]:
            st.error("GROQ_API_KEY is missing from Streamlit Secrets / environment.")
        else:
            with st.spinner("Crafting your LinkedIn post..."):
                draft, err = generate_post_with_groq(config["GROQ_API_KEY"], topic)
            if err:
                st.error(err)
            elif draft is not None:
                st.session_state.draft_post = draft

    draft_value = st.text_area(
        "Post Draft",
        value=st.session_state.draft_post,
        height=320,
        key="draft_editor",
    )
    st.session_state.draft_post = draft_value

    char_count = len(draft_value)
    chunks = split_into_linkedin_chunks(draft_value, MAX_CHUNK_CHARS)
    if char_count <= 3000:
        st.caption(f"Character count: {char_count} / 3,000 (publishes as a single post)")
    else:
        st.caption(
            f"Character count: {char_count} / 3,000+ (automatically splits into {len(chunks)} sequential posts)"
        )

    publish_disabled = (not st.session_state.li_connected) or (not draft_value.strip())
    if st.button("Publish to LinkedIn", type="primary", use_container_width=True, disabled=publish_disabled):
        formatted_to_publish = format_for_linkedin(draft_value)
        publish_chunks = split_into_linkedin_chunks(formatted_to_publish, MAX_CHUNK_CHARS)

        all_ok = True
        for idx, chunk in enumerate(publish_chunks, start=1):
            label = f"Part {idx}/{len(publish_chunks)}" if len(publish_chunks) > 1 else "Post"
            ok, detail = publish_single_linkedin_post(
                access_token=st.session_state.li_access_token,
                author_urn=st.session_state.li_author_urn,
                commentary=chunk,
            )
            if ok:
                st.success(f"{label} published to LinkedIn ({detail}).")
            else:
                all_ok = False
                st.error(f"{label} failed to publish — {detail}")
                break

        if all_ok and publish_chunks:
            st.balloons()


if __name__ == "__main__":
    main()
