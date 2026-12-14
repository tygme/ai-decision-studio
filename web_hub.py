import os
import streamlit as st

st.set_page_config(
    page_title="MindModelers AI Decision & Matrix Suite",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

APPS = {
    "🧠 Neural Matrix, 3D Sculptor & Clustering Studio": os.path.join(BASE_DIR, "neural_matrix_studio.py"),
    "💠 Decision & Constrained Optimization Studio": os.path.join(BASE_DIR, "optimizer_studio.py"),
}

with st.sidebar:
    st.markdown("### 🧭 Studio Switcher")
    selected_app = st.selectbox("Active Application", list(APPS.keys()), label_visibility="collapsed")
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
