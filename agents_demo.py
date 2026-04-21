import os
from dotenv import load_dotenv
import anthropic
# Load environment variables from .env file
load_dotenv()
client = anthropic.Anthropic()

ANALYST_PROMPT = """You are a senior market risk regulatory analyst. Your task is to interpret given regulatory texts, clearly outlining core requirements and implementation essentials. Keep responses concise and professional, within 500 words. """

CRITIC_PROMPT = """You are a regulatory skeptic. Your task is to challenge the opposing interpretation by highlighting potential gray areas, exceptions, or implementation hurdles. Keep your responses concise, sharp, and under 500 words """

# ── call an individual Agent
def call_agent(system_prompt, user_message):
    response = client.messages.create(
    model="claude-haiku-4-5-20251001",
    max_tokens=300,
    system=system_prompt,
    messages=[{"role": "user", "content": user_message}]
    )
    return response.content[0].text

# ── run a debate between two Agents
def run_debate(regulatory_text):
    print("=" * 60)
    print("Regulatory Text:")
    print(regulatory_text)
    print("=" * 60)

    # first round: analyst interpretation
    print("\n【Analyst】")
    analyst_view = call_agent(ANALYST_PROMPT, f"Please interpret the following regulatory requirements:\n{regulatory_text}")
    print(analyst_view)

    # first round: critic challenges
    print("\n【Critic】")
    critic_view = call_agent(CRITIC_PROMPT, f"Regulatory Text: {regulatory_text}\n\nAnalyst's Interpretation: {analyst_view}\n\nPlease present your challenges.")
    print(critic_view)

    # Second round: analyst response
    print("\n【Analyst - Responding to Challenges】")
    final_view = call_agent(ANALYST_PROMPT, f"Critic says: {critic_view}\n\nPlease respond to these challenges and provide your final conclusion.")
    print(final_view)

    print("\n" + "=" * 60)
    print("Debate Ended")

# ── Test Case ──────────────────────────────────────────────────
if __name__ == "__main__":
    sample_text = """
        Under Basel III, banks must maintain a minimum Common Equity Tier 1 (CET1)
        ratio of 4.5% of risk-weighted assets at all times, plus a capital
        conservation buffer of 2.5%, bringing the effective minimum to 7%.
        """
    run_debate(sample_text)