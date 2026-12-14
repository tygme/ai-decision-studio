import os
import sys
import glob
import pandas as pd
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI


@tool
def list_files_in_folder(folder_path: str = "~/ai-projects") -> str:
    """List files inside a local folder on macOS so you can see what files exist."""
    expanded = os.path.expanduser(folder_path)
    if not os.path.isdir(expanded):
        return f"Folder not found: {expanded}"
    entries = sorted(os.listdir(expanded))
    return f"Files in {expanded}:\n" + "\n".join(f" - {e}" for e in entries)


@tool
def analyze_csv_file(file_path: str) -> str:
    """Inspect a local CSV file on macOS and return its row/column shape, column names, summary stats, and top rows."""
    expanded = os.path.expanduser(file_path)
    if not os.path.exists(expanded):
        return f"CSV file not found: {expanded}"
    df = pd.read_csv(expanded)
    return (
        f"CSV: {expanded}\n"
        f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n"
        f"Columns: {list(df.columns)}\n"
        f"Summary Stats:\n{df.describe(include='all').round(2).to_string()}\n"
        f"Sample Rows:\n{df.head(8).to_string(index=False)}"
    )


@tool
def read_text_file(file_path: str, max_chars: int = 8000) -> str:
    """Read a local text, Markdown, log, JSON, or Python code file on macOS."""
    expanded = os.path.expanduser(file_path)
    if not os.path.exists(expanded):
        return f"Text file not found: {expanded}"
    with open(expanded, "r", encoding="utf-8", errors="replace") as f:
        text = f.read(max_chars)
    return f"Text file: {expanded} ({len(text)} chars)\n---\n{text}"


def main():
    if not os.environ.get("GOOGLE_API_KEY"):
        print("\n[ERROR] GOOGLE_API_KEY is not set in this Terminal.")
        print('Run: export GOOGLE_API_KEY="your-key-here" and try again.\n')
        sys.exit(1)

    tools = [list_files_in_folder, analyze_csv_file, read_text_file]
    tool_map = {t.name: t for t in tools}

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.2)
    llm_with_tools = llm.bind_tools(tools)

    messages = [
        SystemMessage(
            content=(
                "You are a helpful local file analyst running on a MacBook Pro. "
                "When the user mentions a folder, CSV, or text file, use your tools to inspect it first, "
                "then give a clear, concise answer. Default folder is ~/ai-projects if no path is given."
            )
        )
    ]

    print("=" * 64)
    print("  GEMINI LOCAL FILE ASSISTANT (gemini-3.5-flash-lite)")
    print("  Ask about any CSV or text file on your Mac.")
    print("  Type 'exit' or 'quit' to close.")
    print("=" * 64)
    print("Try asking: What files are in ~/ai-projects and what is the top region in sample_sales.csv?\n")

    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        messages.append(HumanMessage(content=user_input))

        for _ in range(5):
            ai_msg = llm_with_tools.invoke(messages)
            messages.append(ai_msg)
            if not ai_msg.tool_calls:
                break
            for tc in ai_msg.tool_calls:
                name = tc["name"]
                print(f"  [Using tool: {name}({tc['args']})]")
                result = tool_map[name].invoke(tc["args"])
                messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

        if isinstance(ai_msg.content, list):
            reply = " ".join(b.get("text", "") for b in ai_msg.content if isinstance(b, dict)).strip()
        else:
            reply = str(ai_msg.content).strip()

        print(f"\nGemini> {reply}\n")


if __name__ == "__main__":
    main()
