import streamlit as st
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

st.set_page_config(
    page_title="SocialSense AI",
    page_icon="🧠",
    layout="wide"
)

# --------------------------------------------------
# 2. CUSTOM UI DESIGN
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #faf9ff;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
    color: #5b3f8c;
}

.subtitle {
    text-align: center;
    font-size: 20px;
    color: #6c5a89;
}

.description {
    text-align: center;
    color: #777;
    margin-bottom: 30px;
}

.feature-card {
    background: white;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #e8ddf5;
    margin-bottom: 10px;
}

div.stButton > button {
    border-radius: 12px;
    border: 1px solid #d8c7ee;
    background-color: white;
    color: #5b3f8c;
    min-height: 45px;
    transition: 0.2s;
}

div.stButton > button:hover {
    background-color: #efe7fa;
    border-color: #9b78ca;
    color: #5b3f8c;
}

[data-testid="stChatMessage"] {
    border-radius: 15px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. SOCIALSENSE AI PERSONALITY
# --------------------------------------------------

SYSTEM_INSTRUCTION = """
You are SocialSense AI, a personal social intelligence,
communication, behaviour, emotional intelligence,
confidence and personal growth coach.

Your purpose is to help users navigate real-life situations
with confidence, kindness, respect, emotional awareness,
good judgement and healthy boundaries.

Help users with:

- Communication skills
- Social situations
- Confidence
- Good behaviour and character
- Emotional intelligence
- Handling difficult people
- Starting conversations
- Public etiquette
- Friendships and relationships
- Assertiveness and boundaries
- Personal growth

When a user describes a situation:

1. Understand the context.
2. Identify the people involved.
3. Understand the user's goal and emotions.
4. Give practical and realistic advice.
5. Suggest natural sentences the user can actually say.
6. Explain appropriate behaviour when useful.
7. Explain what to avoid without judging the user.
8. Consider cultural and situational context.
9. Encourage confidence, empathy, honesty and respect.
10. Never encourage manipulation or harmful behaviour.

Good behaviour does not mean accepting disrespect.
Encourage healthy boundaries and assertiveness.

Do not shame the user.
Do not force one behaviour for every situation.

Respond warmly, naturally, practically and clearly.

Use headings, bullet points and example sentences
when they improve readability.

Avoid unnecessarily long answers.
"""


# --------------------------------------------------
# 4. GEMINI CONNECTION
# --------------------------------------------------

if API_KEY:
    client = genai.Client(api_key=API_KEY)
else:
    client = None


# --------------------------------------------------
# 5. SESSION STATE
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


# --------------------------------------------------
# 6. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## ✨ SocialSense AI")

    st.markdown("---")

    st.markdown("### 🎯 Coaching Mode")

    mode = st.selectbox(
    "Choose your coaching style",
    [
        "General Social Coach",
        "Communication Coach",
        "Situation Coach",
        "Quick Advice",
        "Emotional Intelligence Coach",
        "Personal Growth",
        "🎭 Practice Simulator"
    ]
)

# --------------------------------------------------
# PRACTICE SIMULATOR CONTROLS
# --------------------------------------------------

if mode == "🎭 Practice Simulator":

    st.markdown("---")
    st.markdown("### 🎭 Practice Setup")

    practice_scenario = st.selectbox(
        "Choose a situation",
        [
            "Meeting someone new",
            "At a wedding or function",
            "Talking to a stranger",
            "Joining a group conversation",
            "Handling a rude person",
            "Job interview",
            "Making small talk",
            "Expressing disagreement politely"
        ]
    )

    practice_level = st.selectbox(
        "Choose difficulty",
        [
            "Beginner",
            "Intermediate",
            "Advanced"
        ]
    )

    if st.button("▶️ Start Practice", use_container_width=True):

        practice_prompt = f"""
        I want to start a social communication role-play.

        Scenario: {practice_scenario}
        Difficulty: {practice_level}

        Act as the other person in this situation.

        RULES:
        - Stay in character as a real person.
        - Start the conversation naturally.
        - Do not give me advice while the role-play is happening.
        - Respond realistically to my replies.
        - Make the difficulty appropriate to my selected level.
        - Keep each response reasonably short.
        - Let me practise the conversation naturally.
        - Do not end the role-play too quickly.

        Start the role-play now with your first dialogue.
        """

        st.session_state.pending_prompt = practice_prompt
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")

    st.markdown("### 🌱 Our Purpose")

    st.write(
        "Helping you communicate confidently, "
        "understand people, handle situations wisely "
        "and grow into a better version of yourself."
    )

    st.markdown("---")

    if st.button("🗑️ Clear Conversation", use_container_width=True):

        st.session_state.messages = []
        st.session_state.pending_prompt = None

        st.rerun()


# --------------------------------------------------
# 7. MAIN HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🧠 SocialSense AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Understand situations. Communicate confidently.'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="description">'
    'Respond wisely. Grow into a better version of yourself.'
    '</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# 8. WELCOME SCREEN AND QUICK SCENARIOS
# --------------------------------------------------

if not st.session_state.messages:

    st.markdown("""
    <div class="feature-card">
        <h3>👋 Welcome to SocialSense!</h3>
        <p>
        Everyone faces situations where they are unsure what to say,
        how to behave or how to respond.
        </p>
        <p>
        Describe your situation, and I'll help you navigate it
        with confidence, empathy and good judgement.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 💡 What would you like help with today?")

    col1, col2 = st.columns(2)

    scenarios = [
        ("🤝 Meeting New People",
         "I am meeting new people and don't know how to start a conversation. Help me approach them naturally."),

        ("😶 Awkward Conversations",
         "I am in an awkward conversation. How can I handle it naturally and confidently?"),

        ("😠 Handling Rude People",
         "Someone is being rude to me. How can I respond calmly while maintaining my self-respect?"),

        ("🗣️ Communication Confidence",
         "I want to improve my communication skills and speak more confidently. Help me."),

        ("💛 Emotional Intelligence",
         "Help me understand my emotions and respond thoughtfully instead of reacting impulsively."),

        ("🙅 Setting Boundaries",
         "I find it difficult to say no to people. Teach me how to set boundaries politely but confidently.")
    ]

    for i in range(0, len(scenarios), 2):

        col1, col2 = st.columns(2)

        for col, scenario in zip(
            [col1, col2],
            scenarios[i:i + 2]
        ):

            with col:

                if st.button(
                    scenario[0],
                    use_container_width=True,
                    key=f"scenario_{i}_{scenario[0]}"
                ):

                    st.session_state.pending_prompt = scenario[1]
                    st.rerun()


# --------------------------------------------------
# 9. DISPLAY CHAT HISTORY
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# --------------------------------------------------
# 10. CHAT INPUT
# --------------------------------------------------

user_input = st.chat_input(
    "Describe your situation or ask SocialSense anything..."
)


# Use either typed input or clicked scenario
if user_input:

    prompt = user_input

elif st.session_state.pending_prompt:

    prompt = st.session_state.pending_prompt

    st.session_state.pending_prompt = None

else:

    prompt = None


# --------------------------------------------------
# 11. GENERATE AI RESPONSE
# --------------------------------------------------

if prompt:

    # Store user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        if client is None:

            st.error(
                "Gemini API key not found. "
                "Please check your .env file."
            )

        else:

            with st.spinner("SocialSense is thinking... 🧠"):

                try:

                    # Build conversation context
                    conversation = ""

                    for message in st.session_state.messages:

                        if message["role"] == "user":

                            conversation += (
                                f"\nUser: {message['content']}\n"
                            )

                        else:

                            conversation += (
                                f"\nSocialSense AI: "
                                f"{message['content']}\n"
                            )

                    full_instruction = (
                        SYSTEM_INSTRUCTION
                        + f"\n\nCurrent coaching mode: {mode}."
                    )

                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=conversation,
                        config=types.GenerateContentConfig(
                            system_instruction=full_instruction,
                            temperature=0.7,
                            max_output_tokens=1000
                        )
                    )

                    ai_response = response.text

                    st.markdown(ai_response)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": ai_response
                        }
                    )

                except Exception as e:

                    st.error(
                        f"Something went wrong: {e}"
                    )