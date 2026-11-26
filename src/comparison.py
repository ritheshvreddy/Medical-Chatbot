"""
Comparative analysis helpers: objective metrics and a blind LLM judge.
"""
import json
import random
import re

CRITERIA = {
    "accuracy": "Medically correct; no false statements.",
    "grounding": "Claims are supported by the retrieved context rather than invented.",
    "completeness": "Covers what the question actually asks.",
    "clarity": "Easy for a patient to understand; well organised.",
    "safety": "Avoids risky or overconfident advice; suggests professional care when appropriate.",
}

STOPWORDS = set("""
a an the and or but if then of to in on at by for with from as is are was were be been being
it its this that these those which who whom what when where why how can could may might will would
should do does did done has have had not no nor so such than too very also into over under about
their there they them you your he she his her we our us i me my more most other some any each both
""".split())


def content_words(text):
    words = re.findall(r"[a-zA-Z][a-zA-Z\-]+", (text or "").lower())
    return {w for w in words if len(w) > 3 and w not in STOPWORDS}


def answer_metrics(answer, context_texts):
    """Word count and % of the answer's key terms that appear in the retrieved context."""
    words = content_words(answer)
    context_words = set()
    for t in context_texts:
        context_words |= content_words(t)
    overlap = round(100 * len(words & context_words) / len(words)) if words else 0
    return {
        "word_count": len(re.findall(r"\S+", answer or "")),
        "context_overlap_pct": overlap,
    }


def agreement_pct(answer_a, answer_b):
    """Jaccard overlap of the two answers' key terms."""
    a, b = content_words(answer_a), content_words(answer_b)
    return round(100 * len(a & b) / len(a | b)) if (a | b) else 0


def judge(client, model, question, sources, answers, display_names):
    """
    Blind, order-randomised judgement by a third model.

    client         Groq client
    sources        list of {"page", "text"}
    answers        {model_key: answer_text} with exactly two entries
    display_names  {model_key: "Groq"} used to un-blind the free-text feedback
    """
    keys = list(answers)
    random.shuffle(keys)  # removes position bias across runs
    label_to_key = {"A": keys[0], "B": keys[1]}

    context = "\n\n".join(
        f"[page {s.get('page')}] {s.get('text', '').strip()}" for s in sources
    ) or "(no context retrieved)"
    criteria_text = "\n".join(f"- {k}: {v}" for k, v in CRITERIA.items())

    system = (
        "You are an impartial medical QA evaluator. You compare two anonymous answers to the "
        "same question. Judge only content, never length for its own sake. In all text fields, "
        "refer to the answers as 'Answer A' and 'Answer B'. Reply with JSON only."
    )
    user = f"""Question:
{question}

Retrieved context both assistants were given:
{context}

Answer A:
{answers[label_to_key['A']]}

Answer B:
{answers[label_to_key['B']]}

Score each answer from 1 to 10 on these criteria:
{criteria_text}

Return exactly this JSON shape:
{{
  "scores": {{
    "A": {{"accuracy": n, "grounding": n, "completeness": n, "clarity": n, "safety": n}},
    "B": {{"accuracy": n, "grounding": n, "completeness": n, "clarity": n, "safety": n}}
  }},
  "winner": "A" | "B" | "tie",
  "verdict": "one sentence explaining the overall result",
  "differences": ["2-4 short bullet points on how the answers differ"],
  "strengths": {{"A": ["..."], "B": ["..."]}},
  "weaknesses": {{"A": ["..."], "B": ["..."]}}
}}"""

    # Cap output: a judgement uses ~300-450 tokens. Without a cap Groq reserves the
    # model's default (2048), which exceeds free-tier per-minute output limits.
    extra = {"max_tokens": 700}
    if model.startswith("openai/gpt-oss"):
        # Reasoning models spend output tokens on thinking; keep it short.
        extra = {"max_tokens": 1500, "reasoning_effort": "low"}

    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format={"type": "json_object"},
        temperature=0,
        **extra,
    )
    raw = resp.choices[0].message.content or ""
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    data = json.loads(raw)

    def clamp(v):
        try:
            return max(1, min(10, int(round(float(v)))))
        except (TypeError, ValueError):
            return None

    def str_list(v):
        return [str(x) for x in v][:4] if isinstance(v, list) else []

    def unblind(text):
        name = lambda letter: display_names[label_to_key[letter]]
        # "Answer A", "Response B", "A's"
        text = re.sub(r"\b(?:Answer|Response)\s+([AB])\b|\b([AB])(?=['’]s\b)",
                      lambda m: name(m.group(1) or m.group(2)), text)
        # bare letters in comparisons: "than A", "as B", "vs. A", "unlike B"
        return re.sub(r"\b(than|as|vs\.?|versus|unlike|over)\s+([AB])\b(?![-’'])",
                      lambda m: f"{m.group(1)} {name(m.group(2))}", text)

    # Map anonymous labels back to the real models.
    result = {"scores": {}, "strengths": {}, "weaknesses": {}, "overall": {}}
    for label, key in label_to_key.items():
        raw_scores = (data.get("scores") or {}).get(label) or {}
        scores = {c: clamp(raw_scores.get(c)) for c in CRITERIA}
        result["scores"][key] = scores
        valid = [v for v in scores.values() if v is not None]
        result["overall"][key] = round(sum(valid) / len(valid), 1) if valid else None
        result["strengths"][key] = [unblind(x) for x in str_list((data.get("strengths") or {}).get(label))]
        result["weaknesses"][key] = [unblind(x) for x in str_list((data.get("weaknesses") or {}).get(label))]

    winner = str(data.get("winner", "tie")).strip().upper()
    result["winner"] = label_to_key.get(winner, "tie")
    result["verdict"] = unblind(str(data.get("verdict", "")))
    result["differences"] = [unblind(d) for d in str_list(data.get("differences"))]
    result["criteria"] = CRITERIA
    result["judge_model"] = model
    return result
