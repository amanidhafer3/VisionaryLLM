import hashlib
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

import services as ai  # loads .env, so it must come before db
import db

DESCRIBE, GENERATE, RECEIPTS = "Describe image", "Generate image", "Scan documents"
MODES = {
    DESCRIBE: ("Upload an image and ask about it. Follow-up questions keep the same image.",
               "Attach an image and ask a question..."),
    GENERATE: ("Describe your idea in Arabic or English. It becomes a professional prompt, then an image.",
               "Describe the image you want..."),
    RECEIPTS: ("Upload receipts or any document, in Arabic or English. "
               "Receipts and invoices are also saved to your tables.",
               "Attach one or more documents..."),
}

st.set_page_config(page_title="Visionary AI Studio", page_icon="👁️", layout="centered")
st.html(f"<style>{Path(__file__).with_name('style.css').read_text(encoding='utf-8')}</style>")

state = st.session_state
state.setdefault("chats", {mode: [] for mode in MODES})
state.setdefault("vision_image", None)
state.setdefault("vision_turns", [])


def safe(text) -> str:
    """Stop prices such as $5 and $6 from rendering as math. Code blocks are left alone."""
    parts = str(text).split("```")
    return "```".join(p if i % 2 else p.replace("$", "\\$") for i, p in enumerate(parts))


def show(message: dict, key: str) -> None:
    with st.chat_message(message["role"]):
        for image in message.get("images", []):
            st.image(image, width=340)
        if message.get("text"):
            st.markdown(safe(message["text"]))
        if message.get("error"):
            st.error(safe(message["error"]))
        if message.get("generated"):
            st.image(message["generated"], width="stretch")
            st.download_button("Download PNG", message["generated"], "visionary.png", "image/png",
                               key=f"dl-{key}", on_click="ignore")
        if message.get("prompt"):
            with st.expander("Prompt used"):
                st.code(message["prompt"], language=None, wrap_lines=True)
        for scan in message.get("scans", []):
            st.markdown(f"**{safe(scan['name'])}**")
            st.markdown(safe(scan["text"]))
            if scan["status"]:
                st.success(scan["status"])
            for note in scan["notes"]:
                st.warning(note)
            st.divider()


def answer_describe(text: str, uploads: list[tuple[str, bytes]]) -> dict:
    if uploads:
        state.vision_image, state.vision_turns = uploads[0][1], []
    if state.vision_image is None:
        return {"text": "Please attach an image first, using the attach button in the message box."}
    question = text or "Describe this image in detail."
    turns = [*state.vision_turns, {"role": "user", "content": question}]
    reply = ai.describe(state.vision_image, turns)
    state.vision_turns = [*turns, {"role": "assistant", "content": reply}]
    return {"text": reply}


def answer_generate(text: str, style: str, aspect: str, improve: bool, seed: int | None) -> dict:
    if not text:
        return {"text": "Please describe the image you want."}
    prompt, note = text, "Here is your image."
    if improve:
        try:
            prompt = ai.enhance_prompt(text, style, aspect)
        except ai.SetupError:
            raise
        except Exception as exc:
            note = f"Prompt improvement failed ({exc}), so your original text was used."
    return {"text": note, "prompt": prompt, "generated": ai.generate_image(prompt, aspect, seed)}


def answer_receipts(uploads: list[tuple[str, bytes]]) -> dict:
    if not uploads:
        return {"text": "Please attach an image, using the attach button in the message box."}
    lines, scans, errors = [], [], []
    for name, jpeg in uploads:
        digest = hashlib.sha256(jpeg).hexdigest()
        existing = db.find_by_hash(digest)
        if existing:
            lines.append(f"`{name}` is already saved as receipt #{existing}.")
            continue
        try:
            text = ai.read_document(jpeg)
        except ai.SetupError as exc:
            errors.append(str(exc))
            break
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            continue
        scan = {"name": name, "text": text, "status": "", "notes": []}
        scans.append(scan)
        if not ai.is_receipt(text):
            continue
        try:
            data = ai.structure_receipt(text)
            scan["status"] = f"Saved to your tables as receipt #{db.save(data, text, name, digest)}."
            scan["notes"] = ai.check_receipt(data)
        except Exception as exc:
            scan["notes"] = [f"Read, but not saved to the tables: {exc}"]
    return {"text": "\n\n".join(lines), "scans": scans, "error": "\n\n".join(errors)}


def show_saved_tables() -> None:
    receipts, items = db.tables()
    with st.expander(f"Saved receipts ({len(receipts)})"):
        if receipts.empty:
            st.caption("No receipts saved yet.")
            return
        tab_receipts, tab_items = st.tabs(["Receipts", "Items"])
        for tab, frame, name in ((tab_receipts, receipts, "receipts"), (tab_items, items, "items")):
            with tab:
                st.dataframe(frame, hide_index=True, width="stretch")
                st.download_button("Download CSV", frame.to_csv(index=False).encode("utf-8-sig"),
                                   f"{name}.csv", "text/csv", key=f"csv-{name}", on_click="ignore")
        with st.popover("Delete a receipt"):
            chosen = st.selectbox("Receipt number", receipts["id"].tolist())
            if st.button("Delete permanently"):
                db.delete(int(chosen))
                st.rerun()


with st.sidebar:
    st.header("Visionary")
    mode = st.radio("Tool", list(MODES), label_visibility="collapsed")
    st.divider()
    style, aspect, improve, seed = ai.STYLES[0], list(ai.ASPECTS)[0], True, None
    if mode == GENERATE:
        improve = st.toggle("Improve my prompt", value=True)
        style = st.selectbox("Style", ai.STYLES, disabled=not improve)
        aspect = st.selectbox("Format", list(ai.ASPECTS))
        if st.toggle("Fixed seed"):
            seed = int(st.number_input("Seed", 0, 2147483647, 42))
        st.caption(f"Image model: {ai.IMAGE_MODEL}")
    elif mode == DESCRIBE:
        st.caption(f"Model: {ai.VISION_MODEL}")
    else:
        st.caption(f"Model: {ai.VISION_MODEL}")
    if st.button("Clear this chat", width="stretch"):
        state.chats[mode] = []
        if mode == DESCRIBE:
            state.vision_image, state.vision_turns = None, []
        st.rerun()

intro, placeholder = MODES[mode]
st.html(f'<div class="hero"><h1>{mode}</h1><p>{intro}</p></div>')
if mode == RECEIPTS:
    show_saved_tables()

history = state.chats[mode]
for index, message in enumerate(history):
    show(message, f"{mode}-{index}")

accept = {DESCRIBE: True, GENERATE: False, RECEIPTS: "multiple"}[mode]
submitted = st.chat_input(placeholder, accept_file=accept, key=f"input-{mode}",
                          file_type=["png", "jpg", "jpeg", "webp"] if accept else None)

if submitted:
    text = (submitted.text if accept else submitted).strip()
    uploads, bad = [], []
    for file in submitted.files if accept else []:
        try:
            uploads.append((file.name, ai.jpeg_bytes(ai.open_image(file.getvalue()))))
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            bad.append(file.name)

    user = {"role": "user", "text": text, "images": [jpeg for _, jpeg in uploads]}
    history.append(user)
    show(user, "pending")
    with st.spinner("Working on it..."):
        try:
            if bad and not uploads:
                reply = {"error": f"Could not open: {', '.join(bad)}. Please use PNG, JPG or WEBP."}
            elif mode == DESCRIBE:
                reply = answer_describe(text, uploads)
            elif mode == GENERATE:
                reply = answer_generate(text, style, aspect, improve, seed)
            else:
                reply = answer_receipts(uploads)
                if bad:
                    reply["error"] = f"Could not open: {', '.join(bad)}. {reply.get('error', '')}"
        except Exception as exc:
            reply = {"error": str(exc)}
    history.append({"role": "assistant", **reply})
    st.rerun()
