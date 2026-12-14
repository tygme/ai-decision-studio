import os
import subprocess

PYTHON = os.path.expanduser("~/ai-env/bin/python")
STREAMLIT = os.path.expanduser("~/ai-env/bin/streamlit")
PROJECTS = os.path.expanduser("~/ai-projects")

FRIENDLY_NAMES = {
    "optimizer_studio.py": "Optimization Studio (Browser UI)",
    "ask_files.py": "Gemini Local File Assistant (CLI)",
    "ai_ml_showcase.py": "7-Library AI/ML Showcase Dashboard",
}

def is_streamlit_app(filepath: str) -> bool:
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            head = f.read(2048)
        return "import streamlit" in head or "from streamlit" in head
    except OSError:
        return False

while True:
    scripts = sorted(
        f for f in os.listdir(PROJECTS)
        if f.endswith(".py") and f != "menu.py" and not f.startswith("_")
    )

    print("\n" + "=" * 54)
    print("  AI PROJECTS HUB (Auto-Discovers ~/ai-projects/*.py)")
    print("=" * 54)
    for idx, fname in enumerate(scripts, start=1):
        label = FRIENDLY_NAMES.get(fname, fname)
        tag = "[Web UI]" if is_streamlit_app(os.path.join(PROJECTS, fname)) else "[CLI/Plot]"
        print(f"  {idx}. {label:<38} {tag}")
    print("  q. Quit")

    choice = input("\nSelect a project number: ").strip().lower()
    if choice in {"q", "quit", "exit"}:
        break

    if choice.isdigit() and 1 <= int(choice) <= len(scripts):
        selected = scripts[int(choice) - 1]
        full_path = os.path.join(PROJECTS, selected)
        if is_streamlit_app(full_path):
            subprocess.run(["pkill", "-f", "streamlit run"], stderr=subprocess.DEVNULL)
            subprocess.run([
                STREAMLIT, "run", full_path,
                "--server.address", "127.0.0.1",
                "--server.port", "8501",
            ])
        else:
            subprocess.run([PYTHON, full_path], cwd=PROJECTS)
    else:
        print("Invalid selection.")
