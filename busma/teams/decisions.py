"""Read the object portion of a model response before applying team-specific decision rules."""

def remove_markdown(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text

def extract_json_substring(text: str) -> str:
    start = text.find("{")
    if start == -1:
        return text
    stack = []
    end_index = -1
    for i in range(start, len(text)):
        if text[i] == "{":
            stack.append("{")
        elif text[i] == "}":
            if stack:
                stack.pop()
            if not stack:
                end_index = i
                break
    if end_index != -1:
        return text[start : end_index + 1]
    return text[start:]
