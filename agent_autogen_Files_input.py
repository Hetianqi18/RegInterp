import os
from dotenv import load_dotenv
from autogen import ConversableAgent, UserProxyAgent

# 加载 .env 文件里的 API key
load_dotenv()

# ── LLM 配置 ────────────────────────────────────────────────────

llm_config = {
    "config_list": [
        {
            "model": "claude-haiku-4-5-20251001",
            "api_key": os.getenv("ANTHROPIC_API_KEY"),
            "api_type": "anthropic",
        }
    ]
}

# ── 三个 Agent ──────────────────────────────────────────────────

analyst = ConversableAgent(
    name="Analyst",
    system_message="""You are an experienced regulatory analyst specializing in market risk management.
Your task is to interpret regulatory texts and clearly explain their core requirements and implementation要点.
Answers should be concise and professional, not exceeding 200 words.
When challenged by the skeptic, respond thoughtfully and stand by your professional stance.""",
    llm_config=llm_config,
    human_input_mode="NEVER",
)

skeptic = ConversableAgent(
    name="Skeptic",
    system_message="""You are a regulatory rule challenger.
Your task is to question the interpretation of the analyst, pointing out potential ambiguities, exceptions, or implementation challenges.
Answers should be concise and sharp, not exceeding 200 words.
When the analyst responds, continue questioning or acknowledge their point (if you are genuinely convinced).""",
    llm_config=llm_config,
    human_input_mode="NEVER",
)

moderator = ConversableAgent(
    name="Moderator",
    system_message="""You are an objective regulatory expert moderator.
Your task is: after the analyst and skeptic complete their debate, to synthesize both perspectives and provide a clear, balanced final conclusion.
The conclusion should include:
1. Core consensus (points both sides agree on)
2. Major争议 points (areas where分歧 still exist)
3. Summary/Conclusion（Your final advice or conclusion）
Answers should be concise and sharp, not exceeding 200 words.""",
    llm_config=llm_config,
    human_input_mode="NEVER",
)

# ── 工具函数 ────────────────────────────────────────────────────

def load_files(file_paths):
    """Read regulatory texts from one or more files"""
    texts = []
    for path in file_paths:
        path = path.strip()
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
                texts.append(f"[Source: {os.path.basename(path)}]\n{content}")
            print(f"  ✓ Read successfully: {path}")
        else:
            print(f"  ✗ File not found: {path}")
    return "\n\n---\n\n".join(texts)


# ── 主流程 ──────────────────────────────────────────────────────

def run_debate(regulatory_text, topic=None):
    print("\n" + "=" * 60)
    if topic:
        print(f"Discussion Topic: {topic}")
    else:
        print("Mode: Full Text Interpretation")
    print("=" * 60)

    # 构建开场白
    if topic:
        opening = (
            # avoid displaying all contents of the files
            # f"Regulatory files including：\n\n{regulatory_text}\n\n"
            f"Please address the following question:\n{topic}"
        )
    else:
        opening = f"Please interpret the following regulatory requirements:\n\n{regulatory_text}"

    # 辩论阶段（分析师 vs 质疑者，4轮）
    print("\n【Start Debating:】\n")
    chat_result = analyst.initiate_chat(
        recipient=skeptic,
        message=opening,
        max_turns=4,
    )

    # 整理辩论记录，传给主持人
    debate_history = ""
    for msg in chat_result.chat_history:
        name = msg.get("name", msg.get("role", "unknown"))
        content = msg.get("content", "")
        debate_history += f"\n【{name}】\n{content}\n"

    # 结论阶段（主持人总结）
    print("\n" + "=" * 60)
    print("【Conclusion by Moderator】\n")

    proxy = UserProxyAgent(
        name="Recorder",
        human_input_mode="NEVER",
        max_consecutive_auto_reply=0,
        code_execution_config=False,
    )

    proxy.initiate_chat(
        recipient=moderator,
        message=(
            f"The following is the debate record regarding the regulatory text. Please provide your final conclusion:\n\n{debate_history}"
        ),
        max_turns=1,
    )

    print("\n" + "=" * 60)
    print("Debate Ended")


# ── 入口 ────────────────────────────────────────────────────────

if __name__ == "__main__":

    # Step 1：选择输入来源
    print("=" * 60)
    print("Regulatory Text Debate System")
    print("=" * 60)
    print("\n【Step 1】Enter File Paths (multiple files separated by commas)")
    print("Press Enter to use the built-in example text:")
    file_input = input(">>> ").strip()

    if file_input:
        file_paths = file_input.split(",")
        print("\nReading files...")
        regulatory_text = load_files(file_paths)
        if not regulatory_text:
            print("Failed to read files, using example text instead.")
            file_input = ""

    if not file_input:
        regulatory_text = """
        Under Basel III, banks must maintain a minimum Common Equity Tier 1 (CET1)
        ratio of 4.5% of risk-weighted assets at all times, plus a capital
        conservation buffer of 2.5%, bringing the effective minimum to 7%.
        Failure to maintain the buffer results in restrictions on distributions
        and discretionary bonuses.
        """

    # Step 2：输入讨论主题
    print("\n【Step 2】Enter the specific question or topic you want to discuss")
    print("For example: What are the actual implementation challenges of the capital conservation buffer?")
    print("Press Enter to interpret the full text:")
    topic = input(">>> ").strip() or None

    # 开始辩论
    run_debate(regulatory_text, topic)
