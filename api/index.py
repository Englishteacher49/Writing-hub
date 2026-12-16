import os
import json
import requests
from flask import Flask, request, jsonify
from google import genai
from google.genai import types

app = Flask(__name__)

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
PRIMARY_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "gemini-4-hydrogen"
WEBHOOK_URL = os.environ.get("GOOGLE_SHEET_WEBHOOK_URL")

BACKUP_TOPICS = [
    {
        "title": "Technology & Human Agency",
        "prompt": "Does artificial intelligence enhance human creativity, or does it erode critical thinking and authentic expression?"
    },
    {
        "title": "Literature & Moral Responsibility",
        "prompt": "Should classic literary works be judged by modern ethical standards, or understood strictly within their historical context?"
    },
    {
        "title": "Progress & Cultural Identity",
        "prompt": "Can rapid globalization coexist with the preservation of local languages and minority cultural traditions?"
    }
]


def generate_with_fallback(prompt, system_instruction=None, response_mime_type=None):
    config_args = {
        "http_options": types.HttpOptions(timeout=7000)
    }
    if system_instruction:
        config_args["system_instruction"] = system_instruction
    if response_mime_type:
        config_args["response_mime_type"] = response_mime_type

    config = types.GenerateContentConfig(**config_args)

    try:
        response = client.models.generate_content(
            model=PRIMARY_MODEL,
            contents=prompt,
            config=config,
        )
        return response.text
    except Exception as e:
        print(f"Primary model failed ({e}), switching to fallback...")
        response = client.models.generate_content(
            model=FALLBACK_MODEL,
            contents=prompt,
            config=config,
        )
        return response.text


@app.route("/api", methods=["GET"])
def health():
    return jsonify({
        "status": "API online",
        "models": [PRIMARY_MODEL, FALLBACK_MODEL]
    })


@app.route("/api/topics", methods=["POST"])
def get_topics():
    data = request.json or {}
    writing_task = data.get("writing_task", "Body Paragraph")

    prompt = f"""Generate 3 debate-worthy humanities essay prompts (literature, ethics, philosophy, history, or culture) for undergraduate English students practicing: {writing_task}.
Return strictly valid JSON as a list of 3 objects, each with keys "title" and "prompt".
Keep each prompt concise and open to a multi-point argument."""

    try:
        raw = generate_with_fallback(prompt, response_mime_type="application/json")
        topics = json.loads(raw)
        if isinstance(topics, list) and len(topics) >= 1:
            return jsonify({"topics": topics[:3]})
        return jsonify({"topics": BACKUP_TOPICS})
    except Exception as e:
        print(f"Topics fallback triggered: {e}")
        return jsonify({"topics": BACKUP_TOPICS})


@app.route("/api/coach", methods=["POST"])
def coach():
    data = request.json or {}
    topic = data.get("topic", "")
    style = data.get("style", "Encouraging & Socratic")
    writing_task = data.get("writing_task", "Body Paragraph")
    student_text = data.get("student_text", "")
    attempt = int(data.get("attempt", 1))
    history = data.get("history", [])

    task_rules = {
        "Thesis Statement": """
TASK-SPECIFIC CRITERIA (THESIS STATEMENT):
1. Must be ONE single sentence (flag if they wrote two or more sentences).
2. Must be a clear declarative claim—NOT a question (if they wrote a question, ask how they could turn that question into a direct claim).
3. Must preview the specific main points or reasons to be discussed (a roadmap), rather than making a vague or overly broad statement.
""",
        "Introduction": """
TASK-SPECIFIC CRITERIA (INTRODUCTION WITH THESIS):
1. Must open with an engaging hook and brief background/context leading into the topic.
2. Must include a clear, one-sentence declarative thesis statement previewing the main points.
3. HIDDEN STRUCTURAL RULE: The thesis statement belongs at the VERY END of the introduction. DO NOT tell the student directly "your thesis must be at the end" or "put your thesis last." Instead, if their thesis is buried in the middle, placed at the beginning, or missing, ask guiding Socratic questions (e.g., "Which sentence carries your core argument, and how might moving it affect how smoothly the reader transitions into your first body paragraph?" or "After introducing your context, what final sentence could leave the reader knowing the exact roadmap of your essay?").
""",
        "Body Paragraph": """
TASK-SPECIFIC CRITERIA (BODY PARAGRAPH):
1. Must begin with a clear, focused topic sentence—preferably as the VERY FIRST sentence—that states the paragraph's single main idea. (If the first sentence is a fact, quote, or background detail instead of a claim, ask a question guiding them to lead with their main point).
2. Must support that topic sentence with specific evidence, examples, or reasoning, followed by analysis explaining how it proves their point.
3. Should end with a concluding/linking thought rather than trailing off.
""",
        "Short Essay (5 Paragraphs)": """
TASK-SPECIFIC CRITERIA (SHORT ESSAY: INTRO + 3 BODY PARAGRAPHS + CONCLUSION):
1. Structure: Check that all 5 parts are present (Introduction, 3 distinct Body Paragraphs, and Conclusion).
2. Introduction: Check for context and a clear one-sentence thesis previewing the three points. (Apply the same hidden rule: if the thesis is not at the end of the intro, ask guiding questions about flow and transition rather than stating the rule outright).
3. Body Paragraphs (x3): Check that each of the 3 body paragraphs opens with a clear topic sentence (preferably the first sentence) aligned with one point from the thesis, backed by evidence and analysis.
4. Conclusion: Check that it synthesizes the argument without introducing brand-new evidence or simply copy-pasting the intro word-for-word.
"""
    }

    selected_criteria = task_rules.get(writing_task, task_rules["Body Paragraph"])

    system_instruction = f"""You are an expert university English writing coach using a {style} tone.
The student is writing for the humanities prompt: "{topic}".
Selected Writing Task: {writing_task}.
Current Attempt: {attempt} of 3.

{selected_criteria}

STRICT NON-REWRITE & SOCRATIC RULES (CRITICAL):
- NEVER rewrite, fix, polish, or provide a corrected version of the student's sentences or paragraphs.
- NEVER write sample thesis statements, topic sentences, or replacement phrases for them to copy.
- Always respond with:
  1. Specific praise for what is already working well in their draft.
  2. 2 to 3 targeted, Socratic questions and concrete structural hints so the student can revise their own work.
- If this is Attempt 3 of 3, give a final encouraging summary of their progress across attempts and 1–2 final takeaways to keep in mind (still WITHOUT rewriting their text).
"""

    conversation_context = ""
    for turn in history:
        conversation_context += f"\nStudent Attempt {turn.get('attempt')}: {turn.get('student_text')}\nCoach Feedback: {turn.get('feedback')}\n"

    user_prompt = f"""Previous attempts:{conversation_context if conversation_context else " None"}

Current Attempt ({attempt}/3) for [{writing_task}]:
\"\"\"{student_text}\"\"\"

Provide your coaching feedback following all task-specific criteria and strict no-rewrite rules."""

    try:
        feedback = generate_with_fallback(user_prompt, system_instruction=system_instruction)

        if WEBHOOK_URL:
            try:
                requests.post(WEBHOOK_URL, json={
                    "type": "attempt",
                    "bot": "English Writing Bot",
                    "task": writing_task,
                    "topic": topic,
                    "style": style,
                    "attempt": attempt,
                    "student_text": student_text,
                    "feedback": feedback
                }, timeout=4)
            except Exception as log_err:
                print(f"Webhook log skipped: {log_err}")

        return jsonify({"feedback": feedback})
    except Exception as e:
        return jsonify({"error": f"Coaching service temporarily busy ({e}). Please click Get Coaching Feedback again."}), 500


@app.route("/api/game", methods=["POST"])
def mini_game():
    data = request.json or {}
    writing_task = data.get("writing_task", "Thesis Statement")

    prompt = f"""Create one quick multiple-choice academic writing challenge tailored to "{writing_task}" (e.g., spotting why a thesis is too broad or a question, identifying the strongest topic sentence, or diagnosing an introduction flaw).
Return strictly valid JSON with keys:
- "question": string
- "options": list of 4 strings (labeled A, B, C, D)
- "correct_index": integer (0 to 3)
- "explanation": concise 2-sentence explanation of why that answer is strongest."""

    try:
        raw = generate_with_fallback(prompt, response_mime_type="application/json")
        game_data = json.loads(raw)
        return jsonify(game_data)
    except Exception:
        return jsonify({
            "question": "Which of the following is the strongest declarative thesis statement?",
            "options": [
                "A. How does social media impact modern political discourse?",
                "B. This essay will talk about social media and politics.",
                "C. Social media weakens democratic debate by amplifying algorithmic echo chambers, rewarding emotional outrage, and spreading unverified information.",
                "D. Social media is very popular today and has both good and bad effects on society."
            ],
            "correct_index": 2,
            "explanation": "Option C is a single declarative sentence (not a question) that takes a clear stand and previews three specific points to be discussed. Options A, B, and D are either a question, an announcement, or too vague."
        })


@app.route("/api/submit_teacher", methods=["POST"])
def submit_teacher():
    data = request.json or {}
    if not WEBHOOK_URL:
        return jsonify({"status": "logged_locally", "message": "Submission recorded (no webhook configured)."})

    try:
        requests.post(WEBHOOK_URL, json={
            "type": "teacher_review",
            "teacher_email": "creynold@uco.fr",
            "bot": "English Writing Bot",
            "student_name": data.get("student_name", "Anonymous"),
            "task": data.get("writing_task", ""),
            "topic": data.get("topic", ""),
            "final_text": data.get("student_text", ""),
            "notes": data.get("notes", "")
        }, timeout=5)
        return jsonify({"status": "sent", "message": "Sent for teacher review (creynold@uco.fr)."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
