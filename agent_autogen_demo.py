import os
from dotenv import load_dotenv
from autogen import ConversableAgent

# 加载 .env 文件里的 API key
load_dotenv()

# ── AutoGen 配置（使用 Claude API）─────────────────────────────

llm_config = {
    "config_list": [
        {
            "model": "claude-haiku-4-5-20251001",
            "api_key": os.getenv("ANTHROPIC_API_KEY"),
            "api_type": "anthropic",
        }
    ]
}

# ── 两个 Agent ─────────────────────────────────────────────────

analyst = ConversableAgent(
    name="分析师",
    system_message="""你是一位资深市场风险监管分析师。
你的任务是解读监管文本，清晰说明其核心要求和实施要点。
回答简洁、专业，不超过300字。
当质疑者提出问题时，认真回应并给出你的立场。""",
    llm_config=llm_config,
    human_input_mode="NEVER",  # 全自动，不需要人工输入
)

skeptic = ConversableAgent(
    name="质疑者",
    system_message="""你是一位监管规则质疑者。
你的任务是挑战对方的解读，指出潜在的模糊地带、例外情况或实施难点。
回答简洁、犀利，不超过300字。
当分析师回应后，继续追问或承认其观点（如果你被说服了）。""",
    llm_config=llm_config,
    human_input_mode="NEVER",
)

# ── 主流程 ─────────────────────────────────────────────────────

def run_debate(regulatory_text):
    print("=" * 60)
    print("监管文本：")
    print(regulatory_text.strip())
    print("=" * 60)

    # 让分析师发起对话，AutoGen 自动管理来回
    # max_turns=4 = 分析师说2次 + 质疑者说2次
    chat_result = analyst.initiate_chat(
        recipient=skeptic,
        message=f"请解读以下监管要求：\n{regulatory_text}",
        max_turns=4,
    )

    print("\n" + "=" * 60)
    print("辩论结束")

    return chat_result


# ── 入口 ───────────────────────────────────────────────────────

if __name__ == "__main__":
    sample_text = """
    Under Basel III, banks must maintain a minimum Common Equity Tier 1 (CET1)
    ratio of 4.5% of risk-weighted assets at all times, plus a capital
    conservation buffer of 2.5%, bringing the effective minimum to 7%.
    """
    run_debate(sample_text)
