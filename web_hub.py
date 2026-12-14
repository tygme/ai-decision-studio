import os
import hmac
import streamlit as st

st.set_page_config(
    page_title="MindModelers AI Decision & Matrix Suite",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_configured_password() -> str:
    """Read APP_PASSWORD from Streamlit Secrets (cloud) or environment variables (local)."""
    try:
        if "APP_PASSWORD" in st.secrets:
            return str(st.secrets["APP_PASSWORD"]).strip()
    except Exception:
        pass
    return os.environ.get("APP_PASSWORD", "").strip()


def require_password_gate() -> bool:
    expected_pw = get_configured_password()
    # If no APP_PASSWORD is set (e.g. local offline launch), allow immediate entry
    if not expected_pw:
        return True

    if st.session_state.get("authenticated_user", False):
        return True

    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"], .main {
            background: radial-gradient(circle at 80% 15%, #172554 0%, #0b1120 50%, #050811 100%) !important;
            color: #f1f5f9 !important;
        }
        .login-card {
            max-width: 440px;
            margin: 6vh auto 1.2rem auto;
            background: linear-gradient(145deg, rgba(15, 23, 42, 0.94), rgba(30, 41, 59, 0.82));
            border: 1px solid rgba(56, 189, 248, 0.42);
            border-radius: 16px;
            padding: 1.6rem 1.8rem;
            box-shadow: 0 14px 36px rgba(2, 132, 199, 0.22);
        }
        </style>
        <div class="login-card">
            <h2 style="margin:0 0 0.35rem 0; color:#38bdf8;">🔐 MindModelers Decision Studio</h2>
            <p style="margin:0; color:#cbd5e1; font-size:0.92rem;">
                Authorized access only. Enter your studio access password to continue.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, center_col, _ = st.columns([1.1, 1.2, 1.1])
    with center_col:
        with st.form("studio_login_form"):
            entered_pw = st.text_input("Access Password", type="password", placeholder="Enter password...")
            submitted = st.form_submit_button("Unlock Studio", type="primary", use_container_width=True)
            if submitted:
                if hmac.compare_digest(entered_pw.encode("utf-8"), expected_pw.encode("utf-8")):
                    st.session_state["authenticated_user"] = True
                    st.rerun()
                else:
                    st.error("Incorrect password. Please try again.")
    return False


if not require_password_gate():
    st.stop()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

APPS = {
    "🧠 Neural Matrix, 3D Sculptor & Clustering Studio": os.path.join(BASE_DIR, "neural_matrix_studio.py"),
    "💠 Decision & Constrained Optimization Studio": os.path.join(BASE_DIR, "optimizer_studio.py"),
}

with st.sidebar:
    st.markdown("### 🧭 Studio Switcher")
    selected_app = st.selectbox("Active Application", list(APPS.keys()), label_visibility="collapsed")
    if get_configured_password():
        if st.button("🔒 Lock Studio", use_container_width=True):
            st.session_state["authenticated_user"] = False
            st.rerun()
    st.divider()

app_path = APPS[selected_app]
if not os.path.exists(app_path):
    st.error(f"Could not find `{os.path.basename(app_path)}` in `{BASE_DIR}`.")
    st.stop()

with open(app_path, "r", encoding="utf-8") as f:
    source_code = f.read()

lines = []
skip_block = False
paren_depth = 0
for line in source_code.splitlines():
    stripped = line.strip()
    if stripped.startswith("st.set_page_config("):
        skip_block = True
        paren_depth = line.count("(") - line.count(")")
        if paren_depth <= 0:
            skip_block = False
        continue
    if skip_block:
        paren_depth += line.count("(") - line.count(")")
        if paren_depth <= 0:
            skip_block = False
        continue
    lines.append(line)

compiled_app = compile("\n".join(lines), app_path, "exec")
exec(compiled_app, {"__name__": "__main__", "__file__": app_path})
