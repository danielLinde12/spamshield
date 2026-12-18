"""SpamShield: a Streamlit app that flags spam and phishing messages and shows why.

Needs these files in the same folder (made by SpamShield_Model.ipynb):
  spamshield_model.joblib, spamshield_word_weights.joblib, spamshield_utils.py
Optional: spamshield_results.csv, spamshield_best.txt, accuracy_trap.png
"""
import html
import os

# Load the model files from this folder, no matter where the app is started from
# (Streamlit Community Cloud starts apps from the top of the repo).
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import joblib
import pandas as pd
import streamlit as st

from spamshield_utils import clean_text

NAVY, ORANGE, BG = "#1B2540", "#D2691E", "#F6F4EF"
TOKEN_NAMES = {"urltoken": "link", "phonetoken": "phone number", "moneytoken": "money amount",
               "emailtoken": "email address"}
SKIP = {"numtoken"}

st.set_page_config(page_title="SpamShield", page_icon="🛡️", layout="centered")

st.markdown(f"""
<style>
  .stApp {{ background: {BG}; }}
  .ss-header {{ background: {NAVY}; color: #F6F4EF; padding: 18px 24px; border-radius: 14px; margin-bottom: 18px;
               display: flex; align-items: center; gap: 14px; }}
  .ss-header h1 {{ margin: 0; font-size: 30px; color: #F6F4EF; }}
  .ss-header h1 span {{ color: #F0954A; }}
  .ss-header p {{ margin: 2px 0 0; color: #C9D1E3; font-size: 15px; }}
  .ss-card {{ border-radius: 14px; padding: 18px 22px; margin: 10px 0 16px; }}
  .ss-spam {{ background: #FBE9E7; border: 2px solid #C62828; }}
  .ss-safe {{ background: #E8F5E9; border: 2px solid #2E7D32; }}
  .ss-verdict {{ font-size: 24px; font-weight: 700; margin: 0 0 6px; }}
  .ss-spam .ss-verdict {{ color: #C62828; }}
  .ss-safe .ss-verdict {{ color: #2E7D32; }}
  .ss-conf {{ color: {NAVY}; font-size: 16px; margin: 0 0 8px; }}
  .ss-bar {{ height: 10px; border-radius: 6px; background: rgba(0,0,0,0.08); overflow: hidden; }}
  .ss-bar div {{ height: 100%; }}
  .ss-chip {{ display: inline-block; margin: 4px 6px 4px 0; padding: 4px 14px; border-radius: 999px;
             border: 1.5px solid #C25E14; background: #FBE9DC; color: #8A3F0C; font-weight: 600; font-size: 14px; }}
  .ss-msg {{ background: #FFFFFF; border: 1px solid #E4E1D8; border-radius: 12px; padding: 12px 16px;
            color: #333; font-size: 15px; line-height: 1.6; }}
  .ss-msg mark {{ background: #FBE9DC; color: #8A3F0C; padding: 0 3px; border-radius: 4px; font-weight: 600; }}
  .ss-label {{ font-size: 13px; font-weight: 600; color: #4A5368; margin: 14px 0 6px; text-transform: uppercase;
              letter-spacing: 0.05em; }}
  .ss-tip {{ background: #FDF6E7; border: 1px solid #F1E3C2; border-radius: 12px; padding: 12px 16px;
            color: #4A5368; font-size: 14px; margin-top: 18px; }}
</style>
""", unsafe_allow_html=True)

LOGO = """<svg width="44" height="44" viewBox="0 0 64 64" aria-hidden="true">
<path d="M32 4 L54 11 V30 C54 44.5 44.5 54.5 32 60 C19.5 54.5 10 44.5 10 30 V11 Z" fill="#F6F4EF"/>
<path d="M21 20 h22 a4 4 0 0 1 4 4 v11 a4 4 0 0 1 -4 4 h-12 l-6 5 v-5 h-4 a4 4 0 0 1 -4 -4 v-11 a4 4 0 0 1 4 -4 z" fill="#1B2540"/>
<rect x="30.4" y="23.5" width="3.2" height="8.5" rx="1.6" fill="#F0954A"/><circle cx="32" cy="35.2" r="1.9" fill="#F0954A"/></svg>"""

st.markdown(f"""<div class="ss-header">{LOGO}<div><h1>Spam<span>Shield</span></h1>
<p>Flags spam and phishing, and shows why.</p></div></div>""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load("spamshield_model.joblib"), joblib.load("spamshield_word_weights.joblib")


try:
    model, weights = load_model()
except FileNotFoundError:
    st.error("Model files not found. Run SpamShield_Model.ipynb first so spamshield_model.joblib, "
             "spamshield_word_weights.joblib and spamshield_utils.py are in this folder.")
    st.stop()


def analyze(message, top_n=6):
    spam_prob = float(model.predict_proba([message])[0][1])
    is_spam = spam_prob >= 0.5
    tokens = [t for t in clean_text(message).split() if t not in SKIP]
    flagged = sorted({t for t in tokens if weights.get(t, 0) > 0}, key=lambda t: -weights[t])[:top_n]
    return is_spam, spam_prob, flagged


def highlight(message, flagged):
    """Wrap each word of the original message whose cleaned form was flagged."""
    flagged = set(flagged)
    out = []
    for word in message.split(" "):
        cleaned = set(clean_text(word).split())
        safe = html.escape(word)
        out.append(f"<mark>{safe}</mark>" if cleaned & flagged else safe)
    return " ".join(out)


tab_check, tab_models = st.tabs(["Check a message", "How we picked the model"])

with tab_check:
    st.markdown("### Is this message safe?")
    st.caption("Paste a text or email and we'll check it for spam and phishing.")
    examples = {
        "Choose an example...": "",
        "Account locked (phishing)": "URGENT: Your account is locked. Verify now at bit.ly/acct-fix",
        "Prize text (spam)": "Congratulations! You have won a £1000 prize. Call 09061701461 to claim",
        "Friend (safe)": "Hey, are we still meeting at the library at 6?",
    }
    pick = st.selectbox("Try an example", list(examples), label_visibility="collapsed")
    message = st.text_area("Message", value=examples[pick], height=160,
                           placeholder="Paste an email or text message here...", label_visibility="collapsed")
    check = st.button("Check message", type="primary", use_container_width=True)

    if check:
        if not message.strip():
            st.warning("Paste a message first.")
        else:
            is_spam, spam_prob, flagged = analyze(message)
            conf = spam_prob if is_spam else 1 - spam_prob
            kind, title, color = (("ss-spam", "⚠️ Likely spam / phishing", "#C62828") if is_spam
                                  else ("ss-safe", "✅ Looks safe", "#2E7D32"))
            st.markdown(f"""<div class="ss-card {kind}"><p class="ss-verdict">{title}</p>
<p class="ss-conf">Confidence: {conf:.0%}</p>
<div class="ss-bar"><div style="width:{conf*100:.1f}%; background:{color}"></div></div></div>""",
                        unsafe_allow_html=True)

            if is_spam and flagged:
                chips = "".join(f'<span class="ss-chip">{html.escape(TOKEN_NAMES.get(w, w))}</span>' for w in flagged)
                st.markdown(f'<p class="ss-label">Words that raised the flag</p>{chips}', unsafe_allow_html=True)
                body = highlight(message, flagged)
            else:
                if not is_spam:
                    st.markdown("No strong spam signals found.")
                body = html.escape(message)
            st.markdown(f'<p class="ss-label">Original message</p><div class="ss-msg">{body}</div>',
                        unsafe_allow_html=True)

    st.markdown('<div class="ss-tip">💡 <b>Quick tip:</b> avoid clicking links in messages from unknown senders, '
                "even if they look urgent.</div>", unsafe_allow_html=True)
    st.caption("Your message is only used to make this prediction. It isn't saved.")

with tab_models:
    st.markdown("### How we picked the model")
    st.caption("All models were trained on 80% of the SMS Spam Collection and scored on the other 20%.")
    best = open("spamshield_best.txt").read().strip() if os.path.exists("spamshield_best.txt") else None
    if os.path.exists("spamshield_results.csv"):
        res = pd.read_csv("spamshield_results.csv", index_col=0)
        models_only = res.drop(index=[i for i in res.index if "dummy" in i.lower()], errors="ignore")
        cols = st.columns(len(models_only))
        for col, (name, row) in zip(cols, models_only.iterrows()):
            with col:
                st.markdown(f"**{name}**")
                st.caption("🏆 Best model" if name == best else "\u00a0")
                st.metric("Precision", f"{row['precision']:.3f}")
                st.metric("Recall", f"{row['recall']:.3f}")
                st.metric("F1", f"{row['F1']:.3f}")
        st.markdown("#### Full results")
        st.dataframe(res[["accuracy", "precision", "recall", "F1"]].round(3), use_container_width=True)
    else:
        st.info("Run the model notebook to create spamshield_results.csv.")
    if os.path.exists("accuracy_trap.png"):
        st.markdown("#### Why we don't trust accuracy")
        st.image("accuracy_trap.png", use_container_width=True)
    st.markdown("- **Precision:** when we flag a message, how often it's really spam.\n"
                "- **Recall:** how much of the real spam we catch.\n"
                "- **F1:** only high when both are high. The model with the best F1 goes into the app.")