import html
import uuid

import streamlit as st

from core.chatbot import SupportChatbot, get_classifier


@st.cache_resource(show_spinner="Loading models...")
def load_bot_factory():
    get_classifier()
    return SupportChatbot


st.set_page_config(
    page_title="Support Assistant",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- ألوان الفئات ----------
CATEGORY_STYLE = {
    "ACCOUNT": ("Account", "#6366f1"),
    "CANCEL": ("Cancellation", "#ef4444"),
    "CONTACT": ("Contact", "#0ea5e9"),
    "DELIVERY": ("Delivery", "#10b981"),
    "FEEDBACK": ("Feedback", "#ec4899"),
    "INVOICE": ("Invoice", "#8b5cf6"),
    "ORDER": ("Order", "#f97316"),
    "PAYMENT": ("Payment", "#14b8a6"),
    "REFUND": ("Refund", "#f59e0b"),
    "SHIPPING": ("Shipping", "#3b82f6"),
    "SUBSCRIPTION": ("Subscription", "#a855f7"),
    "OUT_OF_SCOPE": ("Out of scope", "#ef4444"),
    "BLOCKED": ("Blocked request", "#f97316"),
}

EXAMPLES = [
    "How long do I have to return an item?",
    "I was charged twice for my order",
    "Can I cancel my order after it shipped?",
]

# ---------- التنسيق ----------
CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 880px; padding-top: 2rem; padding-bottom: 6rem;}

/* ---------- الشريط الجانبي ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f1222 0%, #0b0d18 100%);
    border-right: 1px solid rgba(148, 163, 184, .10);
}
section[data-testid="stSidebar"] > div:first-child {padding-top: 1.2rem;}

.sb-brand {
    display: flex; align-items: center; gap: .6rem;
    padding: .4rem .6rem 1rem; color: #f1f5f9; font-weight: 700; font-size: 1.02rem;
}
.sb-logo {
    width: 30px; height: 30px; border-radius: 9px; display: grid; place-items: center;
    background: linear-gradient(135deg, #6366f1, #22d3ee); font-size: .95rem;
    box-shadow: 0 6px 16px rgba(99, 102, 241, .4);
}
.sb-group {
    font-size: .68rem; text-transform: uppercase; letter-spacing: .12em;
    color: #64748b; padding: 1rem .7rem .4rem; font-weight: 600;
}
.sb-foot {
    font-size: .78rem; color: #64748b; line-height: 1.55; padding: .6rem .7rem;
    border-top: 1px solid rgba(148, 163, 184, .10); margin-top: 1rem;
}

/* زر محادثة جديدة */
section[data-testid="stSidebar"] .st-key-new_chat button {
    background: linear-gradient(135deg, #6366f1, #4f46e5) !important;
    color: #fff !important; border: none !important; border-radius: 12px !important;
    font-weight: 600; box-shadow: 0 8px 20px rgba(79, 70, 229, .35);
    padding: .55rem 1rem;
}
section[data-testid="stSidebar"] .st-key-new_chat button:hover {
    filter: brightness(1.08); transform: translateY(-1px);
}

/* عناصر قائمة المحادثات: شفافة، تتلون عند المرور والتحديد */
section[data-testid="stSidebar"] [class*="st-key-conv_"] button {
    background: transparent !important; border: 1px solid transparent !important;
    color: #cbd5e1 !important; border-radius: 10px !important;
    justify-content: flex-start !important; text-align: start !important;
    font-weight: 400; padding: .5rem .7rem; white-space: nowrap;
    overflow: hidden; text-overflow: ellipsis; transition: background .15s ease;
}
section[data-testid="stSidebar"] [class*="st-key-conv_"] button:hover {
    background: rgba(148, 163, 184, .10) !important; color: #f8fafc !important;
}
section[data-testid="stSidebar"] [class*="st-key-active_"] button {
    background: rgba(99, 102, 241, .16) !important;
    border-color: rgba(99, 102, 241, .35) !important;
    color: #f8fafc !important; font-weight: 600;
}

/* زر الحذف بلون تحذيري خفيف */
section[data-testid="stSidebar"] .st-key-delete_chat button {
    background: transparent !important; color: #fca5a5 !important;
    border: 1px solid rgba(248, 113, 113, .25) !important; border-radius: 10px !important;
}
section[data-testid="stSidebar"] .st-key-delete_chat button:hover {
    background: rgba(248, 113, 113, .08) !important;
}

/* ---------- المحتوى الرئيسي ---------- */
.hero {
    background: linear-gradient(135deg, #312e81 0%, #1e3a8a 55%, #0e7490 100%);
    border-radius: 18px; padding: 1.5rem 1.8rem; color: #fff;
    box-shadow: 0 12px 32px rgba(49, 46, 129, .35); margin-bottom: 1.4rem;
}
.hero h1 {font-size: 1.6rem; margin: 0; font-weight: 700; color: #fff;}
.hero p {margin: .35rem 0 0; opacity: .85; font-size: .95rem;}
.empty {
    text-align: center; padding: 2.4rem 1rem 1.2rem; color: #94a3b8;
    border: 1px dashed rgba(148, 163, 184, .35); border-radius: 16px; margin-bottom: 1rem;
}
.empty h3 {color: #e2e8f0; margin-bottom: .3rem;}
.meta {display: flex; flex-wrap: wrap; align-items: center; gap: .6rem; margin: .6rem 0 .2rem;}
.badge {
    display: inline-block; padding: .18rem .7rem; border-radius: 999px;
    font-size: .75rem; font-weight: 600; letter-spacing: .02em;
}
.conf-wrap {display: flex; align-items: center; gap: .5rem; font-size: .78rem; color: #94a3b8;}
.conf-bar {width: 140px; height: 6px; background: rgba(148, 163, 184, .2); border-radius: 999px; overflow: hidden;}
.conf-fill {height: 100%; border-radius: 999px; background: linear-gradient(90deg, #6366f1, #22d3ee);}
.rtl {direction: rtl; text-align: right;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------- مكونات العرض ----------
def pretty_file(name: str) -> str:
    return name.replace(".md", "").replace("_", " ").title()


def category_badge(category: str) -> str:
    label, color = CATEGORY_STYLE.get(category, (category.title(), "#64748b"))
    return (
        f'<span class="badge" style="background:{color}22; color:{color}; '
        f'border:1px solid {color}66">{html.escape(label)}</span>'
    )


def confidence_bar(value: float) -> str:
    pct = max(0, min(100, round(value * 100)))
    return (
        '<div class="conf-wrap"><span>Confidence</span>'
        f'<div class="conf-bar"><div class="conf-fill" style="width:{pct}%"></div></div>'
        f"<span>{pct}%</span></div>"
    )


def render_sources(sources: list[dict]) -> None:
    grouped: dict[str, list[str]] = {}
    for s in sources:
        name = pretty_file(s["file"])
        section = " ".join(str(s["section"]).split())
        sections = grouped.setdefault(name, [])
        if section not in sections:
            sections.append(section)

    with st.expander(f"📚 Sources ({len(grouped)})"):
        lines = []
        for file_name, sections in grouped.items():
            lines.append(f"**{file_name}**")
            lines.extend(f"- {section}" for section in sections)
        st.markdown("\n".join(lines))


def render_user(text: str) -> None:
    with st.chat_message("user", avatar="🧑"):
        st.markdown(f'<div dir="auto">{html.escape(text)}</div>', unsafe_allow_html=True)


def render_turn(turn) -> None:
    st.markdown(turn.answer)

    if turn.category:
        if turn.category in ("OUT_OF_SCOPE", "BLOCKED"):
            meta = f'<div class="meta">{category_badge(turn.category)}</div>'
        else:
            meta = (
                f'<div class="meta">{category_badge(turn.category)}'
                f'{confidence_bar(turn.category_confidence or 0)}</div>'
            )
        st.markdown(meta, unsafe_allow_html=True)

    if turn.english_only_warning:
        st.info("The classifier is trained on English only, so the category may be less accurate for Arabic.")

    if turn.abstained:
        st.warning("Not enough information in our policies. This request has been escalated to a human agent.")
    elif turn.sources:
        render_sources(turn.sources)

    if turn.error:
        st.caption("⚠️ Answer built from the policy excerpt because the language model was unavailable.")


# ---------- إدارة المحادثات ----------
def create_session() -> str:
    sid = uuid.uuid4().hex[:8]
    st.session_state.sessions[sid] = load_bot_factory()()
    st.session_state.active = sid
    return sid


def conversation_title(bot: SupportChatbot) -> str:
    first = next((m["content"] for m in bot.chat_history if m["role"] == "user"), None)
    if not first:
        return "New conversation"
    return first if len(first) <= 40 else first[:37] + "..."


if "sessions" not in st.session_state:
    st.session_state.sessions = {}
    st.session_state.active = None
if not st.session_state.sessions:
    create_session()
if st.session_state.active not in st.session_state.sessions:
    st.session_state.active = next(iter(st.session_state.sessions))


# ---------- الشريط الجانبي ----------
with st.sidebar:
    st.markdown(
        '<div class="sb-brand"><div class="sb-logo">💬</div>Support Assistant</div>',
        unsafe_allow_html=True,
    )

    if st.button("New conversation", key="new_chat", icon=":material/add:", use_container_width=True):
        create_session()
        st.rerun()

    convs = list(reversed(list(st.session_state.sessions)))
    with_history = [sid for sid in convs if st.session_state.sessions[sid].chat_history]
    empty_ones = [sid for sid in convs if sid not in with_history]

    def conv_list(ids, title):
        if not ids:
            return
        st.markdown(f'<div class="sb-group">{title}</div>', unsafe_allow_html=True)
        for sid in ids:
            is_active = sid == st.session_state.active
            prefix = "active_" if is_active else "conv_"
            if st.button(conversation_title(st.session_state.sessions[sid]),
                         key=f"{prefix}{sid}", use_container_width=True):
                st.session_state.active = sid
                st.rerun()

    conv_list(with_history, "Recent")
    if empty_ones:
        conv_list(empty_ones, "Untitled")

    current = st.session_state.sessions[st.session_state.active]
    if current.chat_history:
        st.markdown("<div style='height:.8rem'></div>", unsafe_allow_html=True)
        if st.button("Delete this conversation", key="delete_chat", icon=":material/delete:",
                     use_container_width=True):
            del st.session_state.sessions[st.session_state.active]
            if not st.session_state.sessions:
                create_session()
            else:
                st.session_state.active = next(iter(st.session_state.sessions))
            st.rerun()

    st.markdown(
        '<div class="sb-foot">Answers come only from our policy documents. '
        "Requests without enough information are escalated to a human agent.</div>",
        unsafe_allow_html=True,
    )


# ---------- المحتوى الرئيسي ----------
bot: SupportChatbot = st.session_state.sessions[st.session_state.active]

st.markdown(
    '<div class="hero"><h1>Customer Support Assistant</h1>'
    "<p>Ask about orders, delivery, refunds, payments, invoices, and your account.</p></div>",
    unsafe_allow_html=True,
)

# عرض المحادثة السابقة
for message in bot.chat_history:
    if message["role"] == "user":
        render_user(message["content"])
    else:
        with st.chat_message("assistant", avatar="🤖"):
            render_turn(message["turn"])

# شاشة الترحيب للمحادثات الجديدة
question = None
if not bot.chat_history:
    st.markdown(
        '<div class="empty"><h3>How can we help today?</h3>'
        "<div>Choose a question below or type your own.</div></div>",
        unsafe_allow_html=True,
    )
    cols = st.columns(len(EXAMPLES))
    for col, example in zip(cols, EXAMPLES):
        if col.button(example, key=f"ex_{example}", use_container_width=True):
            question = example

question = st.chat_input("Describe your problem…") or question

# معالجة السؤال الجديد
if question and question.strip():
    render_user(question)
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Checking our policies…"):
            try:
                bot.ask(question)
            except Exception as error:
                st.error(f"Something went wrong: {error}")
                st.stop()
    st.rerun()