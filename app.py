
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
LINKEDIN_API_VERSION = "202606"
GROQ_MODEL = "openai/gpt-oss-120b"
MAX_CHUNK_CHARS = 2950

SYSTEM_PROMPT = """You are an expert LinkedIn SEO and inbound lead-generation copywriter.
When given a topic, write a high-performing LinkedIn post that follows this exact structure:
1. Strong 2-line keyword-rich hook at the top to stop the scroll and maximize searchability.
2. Scannable practical insights with short paragraphs, clear takeaways, and concrete value.
3. A low-friction comment or DM call-to-action (CTA) that encourages natural engagement.
4. 3 to 5 relevant, targeted hashtags at the end.

Write clean copy without wrapping the entire post in code fences. Keep it sharp, credible, and easy to read."""


def sanitize_ascii(value: Optional[str]) -> str:
    if not value:
        return ""
    return "".join(ch for ch in str(value).strip() if ord(ch) < 128)


def load_config() -> Dict[str, str]:
    keys = [
        "GROQ_API_KEY",
        "LINKEDIN_CLIENT_ID",
        "LINKEDIN_CLIENT_SECRET",
        "LINKEDIN_REDIRECT_URI",
    ]
    cfg: Dict[str, str] = {}
    for key in keys:
        raw_val: Optional[str] = None
        try:
            if key in st.secrets:
                raw_val = st.secrets[key]
        except Exception:
            raw_val = None
        if not raw_val:
            raw_val = os.environ.get(key, "")
        cfg[key] = sanitize_ascii(raw_val)
    return cfg


def _map_range(text: str, upper_base: int, lower_base: int, digit_base: Optional[int] = None) -> str:
    out: List[str] = []
    for ch in text:
        code = ord(ch)
        if 65 <= code <= 90:
            out.append(chr(upper_base + (code - 65)))
        elif 97 <= code <= 122:
            out.append(chr(lower_base + (code - 97)))
        elif digit_base is not None and 48 <= code <= 57:
            out.append(chr(digit_base + (code - 48)))
        else:
            out.append(ch)
    return "".join(out)


def to_sans_bold(text: str) -> str:
    return _map_range(text, 0x1D5D4, 0x1D5EE, 0x1D7EC)


def to_sans_italic(text: str) -> str:
    return _map_range(text, 0x1D608, 0x1D622, None)


def to_sans_bold_italic(text: str) -> str:
    return _map_range(text, 0x1D63C, 0x1D656, None)


def format_for_linkedin(text: str) -> str:
    if not text:
        return ""

    result = re.sub(r"```[a-zA-Z0-9_-]*\n([\s\S]*?)```", r"\1", text)
    result = re.sub(r"^\s*(?:[-*_]){3,}\s*$", "", result, flags=re.MULTILINE)

    url_map: Dict[str, str] = {}

    def _stash_url(match: re.Match) -> str:
        token = f"__LIURLPROTECT{len(url_map)}__"
        url_map[token] = match.group(0)
        return token

    result = re.sub(r"https?://[^\s<>\"]+", _stash_url, result)

    result = re.sub(
        r"^\s{0,3}#{1,6}\s+(.+?)\s*$",
        lambda m: to_sans_bold(m.group(1).strip()),
        result,
        flags=re.MULTILINE,
    )
    result = re.sub(
        r"\*\*\*([^\*\n]+?)\*\*\*",
        lambda m: to_sans_bold_italic(m.group(1).strip()),
        result,
    )
    result = re.sub(
        r"\*\*([^\*\n]+?)\*\*",
        lambda m: to_sans_bold(m.group(1).strip()),
        result,
    )
    result = re.sub(
        r"__([^_\n]+?)__",
        lambda m: to_sans_bold(m.group(1).strip()),
        result,
    )
    result = re.sub(
        r"//([^/\n]+?)//",
        lambda m: to_sans_bold(m.group(1).strip()),
        result,
    )
    result = re.sub(
        r"(?<!\*)\*([^\*\n]+?)\*(?!\*)",
        lambda m: to_sans_italic(m.group(1).strip()),
        result,
    )
    result = re.sub(
        r"(?<!_)_([^_\n]+?)_(?!_)",
        lambda m: to_sans_italic(m.group(1).strip()),
        result,
    )
    result = re.sub(r"^\s*[-*]\s+", "• ", result, flags=re.MULTILINE)

    for token, original in url_map.items():
        result = result.replace(token, original)

    result = re.sub(r"\n{3,}", "\n\n", result).strip()
    return result


def split_into_linkedin_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS) -> List[str]:
    clean = text.strip()
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]

    prefix_budget = 12
    effective_limit = max(200, max_chars - prefix_budget)
    paragraphs = clean.split("\n\n")
    pieces: List[str] = []
    current = ""

    def _split_long_paragraph(para: str) -> List[str]:
        segments: List[str] = []
        sentences = re.split(r"(?<=[.!?।])\s+", para)
        buf = ""
        for sent in sentences:
            if len(sent) > effective_limit:
                if buf:
                    segments.append(buf.strip())
                    buf = ""
                for i in range(0, len(sent), effective_limit):
                    segments.append(sent[i : i + effective_limit].strip())
                continue
            candidate = f"{buf} {sent}".strip() if buf else sent
            if len(candidate) <= effective_limit:
                buf = candidate
            else:
                if buf:
                    segments.append(buf.strip())
                buf = sent
        if buf:
            segments.append(buf.strip())
        return segments

    for para in paragraphs:
        sub_parts = [para] if len(para) <= effective_limit else _split_long_paragraph(para)
        for part in sub_parts:
            candidate = f"{current}\n\n{part}".strip() if current else part
            if len(candidate) <= effective_limit:
                current = candidate
            else:
                if current:
                    pieces.append(current)
                current = part

    if current:
        pieces.append(current)

    total = len(pieces)
    if total == 1:
        return pieces

    numbered: List[str] = []
    for idx, piece in enumerate(pieces, start=1):
        entry = f"({idx}/{total}) {piece}"
        if len(entry) > max_chars:
            entry = entry[:max_chars].rstrip()
        numbered.append(entry)
    return numbered


def build_auth_url(client_id: str, redirect_uri: str, state: str = "li_post_agent_auth") -> str:
    query = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "state": state,
        "scope": "openid profile w_member_social",
    }
    return f"{LINKEDIN_AUTH_URL}?{urllib.parse.urlencode(query)}"


def exchange_auth_code(
    code: str, client_id: str, client_secret: str, redirect_uri: str
) -> Tuple[Optional[Dict], Optional[str]]:
    resp = requests.post(
        LINKEDIN_TOKEN_URL,
        data={
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri,
            "client_id": client_id,
            "client_secret": client_secret,
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=30,
    )
    if resp.status_code != 200:
        return None, f"OAuth token error (HTTP {resp.status_code}): {resp.text}"
    return resp.json(), None


def get_userinfo(access_token: str) -> Tuple[Optional[Dict], Optional[str]]:
    resp = requests.get(
        LINKEDIN_USERINFO_URL,
        headers={
            "Authorization": f"Bearer {access_token}",
            "X-Restli-Protocol-Version": "2.0.0",
        },
        timeout=30,
    )
    if resp.status_code != 200:
        return None, f"Userinfo error (HTTP {resp.status_code}): {resp.text}"
    return resp.json(), None


def publish_post_chunk(access_token: str, author_urn: str, commentary: str) -> Tuple[bool, str]:
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Linkedin-Version": LINKEDIN_API_VERSION,
        "X-Restli-Protocol-Version": "2.0.0",
        "Content-Type": "application/json",
    }
    body = {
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
    resp = requests.post(LINKEDIN_POSTS_URL, json=body, headers=headers, timeout=30)
    if 200 <= resp.status_code < 300:
        urn = resp.headers.get("x-restli-id", "created")
        return True, f"HTTP {resp.status_code} | Post URN: {urn}"
    return False, f"HTTP {resp.status_code} | Body: {resp.text}"


def generate_linkedin_draft(api_key: str, topic: str) -> Tuple[Optional[str], Optional[str]]:
    try:
        client = Groq(api_key=api_key)
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Create a LinkedIn post about: {topic.strip()}"},
            ],
            temperature=0.7,
        )
        raw = completion.choices[0].message.content or ""
        if not raw.strip():
            return None, "Groq returned an empty response. Try again."
        return format_for_linkedin(raw), None
    except Exception as exc:
        return None, f"Groq API error: {exc}"


def init_state() -> None:
    defaults = {
        "connected": False,
        "access_token": "",
        "sub": "",
        "author_urn": "",
        "display_name": "",
        "post_draft_area": "",
        "oauth_error": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def process_oauth_redirect(cfg: Dict[str, str]) -> None:
    code = st.query_params.get("code")
    err = st.query_params.get("error")

    if err:
        desc = st.query_params.get("error_description", err)
        st.session_state.oauth_error = f"LinkedIn sign-in failed: {desc}"
        st.query_params.clear()
        st.rerun()

    if code and not st.session_state.connected:
        if not cfg["LINKEDIN_CLIENT_ID"] or not cfg["LINKEDIN_CLIENT_SECRET"] or not cfg["LINKEDIN_REDIRECT_URI"]:
            st.session_state.oauth_error = (
                "LinkedIn OAuth secrets are missing (LINKEDIN_CLIENT_ID, LINKEDIN_CLIENT_SECRET, LINKEDIN_REDIRECT_URI)."
            )
            st.query_params.clear()
            st.rerun()

        token_json, token_err = exchange_auth_code(
            code=code,
            client_id=cfg["LINKEDIN_CLIENT_ID"],
            client_secret=cfg["LINKEDIN_CLIENT_SECRET"],
            redirect_uri=cfg["LINKEDIN_REDIRECT_URI"],
        )
        if token_err or not token_json:
            st.session_state.oauth_error = token_err or "Failed to exchange authorization code."
            st.query_params.clear()
            st.rerun()

        token = sanitize_ascii(token_json.get("access_token", ""))
        info_json, info_err = get_userinfo(token)
        if info_err or not info_json:
            st.session_state.oauth_error = info_err or "Failed to fetch LinkedIn user profile."
            st.query_params.clear()
            st.rerun()

        sub = sanitize_ascii(info_json.get("sub", ""))
        name = (
            info_json.get("name")
            or f"{info_json.get('given_name', '')} {info_json.get('family_name', '')}".strip()
            or "LinkedIn User"
        )
        if not sub:
            st.session_state.oauth_error = "LinkedIn userinfo did not return a 'sub' ID."
            st.query_params.clear()
            st.rerun()

        st.session_state.connected = True
        st.session_state.access_token = token
        st.session_state.sub = sub
        st.session_state.author_urn = f"urn:li:person:{sub}"
        st.session_state.display_name = name
        st.session_state.oauth_error = ""
        st.query_params.clear()
        st.rerun()


def render_connection_bar(cfg: Dict[str, str]) -> None:
    if st.session_state.oauth_error:
        st.error(st.session_state.oauth_error)

    if not st.session_state.connected:
        ready = bool(cfg["LINKEDIN_CLIENT_ID"] and cfg["LINKEDIN_REDIRECT_URI"])
        if ready:
            auth_url = build_auth_url(cfg["LINKEDIN_CLIENT_ID"], cfg["LINKEDIN_REDIRECT_URI"])
            st.link_button(
                "Connect LinkedIn (Sign in with Google)",
                url=auth_url,
                use_container_width=True,
                type="primary",
            )
            st.caption('Tip: You can choose **"Sign in with Google"** on LinkedIn\'s login screen.')
        else:
            st.button(
                "Connect LinkedIn (Sign in with Google)",
                use_container_width=True,
                disabled=True,
            )
            st.caption(
                'Configure LinkedIn secrets to enable login; you can choose **"Sign in with Google"** on LinkedIn\'s login screen.'
            )
    else:
        left_col, right_col = st.columns([4, 1], vertical_alignment="center")
        with left_col:
            st.success(f"Connected to LinkedIn as {st.session_state.display_name}")
        with right_col:
            if st.button("Disconnect", use_container_width=True):
                st.session_state.connected = False
                st.session_state.access_token = ""
                st.session_state.sub = ""
                st.session_state.author_urn = ""
                st.session_state.display_name = ""
                st.rerun()


def main() -> None:
    init_state()
    cfg = load_config()
    process_oauth_redirect(cfg)

    st.title("LinkedIn Post Agent")
    render_connection_bar(cfg)

    st.divider()

    topic = st.text_input(
        "Enter your topic",
        placeholder="e.g., Best techniques for EOT claim",
    )

    if st.button("Generate LinkedIn Post", type="primary", use_container_width=True):
        if not topic.strip():
            st.warning("Please enter a topic before generating.")
        elif not cfg["GROQ_API_KEY"]:
            st.error("GROQ_API_KEY is missing in Streamlit Secrets.")
        else:
            with st.spinner("Generating your post..."):
                draft, err = generate_linkedin_draft(cfg["GROQ_API_KEY"], topic)
            if err:
                st.error(err)
            elif draft:
                st.session_state.post_draft_area = draft
                st.rerun()

    edited_draft = st.text_area(
        "Post Draft",
        height=320,
        key="post_draft_area",
    )

    char_total = len(edited_draft)
    planned_chunks = split_into_linkedin_chunks(edited_draft, MAX_CHUNK_CHARS)
    if char_total <= 3000:
        st.caption(f"Character count: {char_total} / 3,000 (single post)")
    else:
        st.caption(
            f"Character count: {char_total} / 3,000+ (will publish sequentially in {len(planned_chunks)} parts)"
        )

    can_publish = st.session_state.connected and bool(edited_draft.strip())
    if st.button("Publish to LinkedIn", type="primary", use_container_width=True, disabled=not can_publish):
        final_text = format_for_linkedin(edited_draft)
        chunks_to_publish = split_into_linkedin_chunks(final_text, MAX_CHUNK_CHARS)

        success_all = True
        for idx, chunk in enumerate(chunks_to_publish, start=1):
            part_label = f"Part {idx}/{len(chunks_to_publish)}" if len(chunks_to_publish) > 1 else "Post"
            ok, msg = publish_post_chunk(
                access_token=st.session_state.access_token,
                author_urn=st.session_state.author_urn,
                commentary=chunk,
            )
            if ok:
                st.success(f"{part_label} published successfully ({msg}).")
            else:
                success_all = False
                st.error(f"{part_label} failed — {msg}")
                break

        if success_all and chunks_to_publish:
            st.balloons()


if __name__ == "__main__":
    main()
