import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process

load_dotenv()

# CrewAI uses OpenAI by default，but we change it to Claude
os.environ["OPENAI_API_KEY"] = "dummy"  # CrewAI needs this env var to initialize, but we won't use it
os.environ["OPENAI_API_BASE"] = "https://api.anthropic.com/v1"

# define LLM（use Claude）
from crewai import LLM

claude = LLM(
        model="claude-haiku-4-5-20251001",
        api_key=os.getenv("ANTHROPIC_API_KEY"),
    )

# ── 定义 Agent ──────────────────────────────────────────

researcher = Agent(
        role="监管研究员",
        goal="深入研究巴塞尔协议中的市场风险资本要求，提炼关键规则",
        backstory="你在国际清算银行工作多年，专注巴塞尔框架研究，擅长把复杂规则讲清楚。",
        llm=claude,
        verbose=True,
    )

analyst = Agent(
        role="风险分析师",
        goal="基于研究员的发现，分析对银行实际操作的影响，指出主要挑战",
        backstory="你在顶级投行做了10年市场风险，熟悉监管落地的痛点。",
        llm=claude,
        verbose=True,
    )

# ── 定义 Task ──────────────────────────────────────────

research_task = Task(
        description="请简要梳理巴塞尔III中FRTB（基础交易账户审查）的核心变化，重点是内部模型法（IMA）的资格要求。",
        expected_output="一份300字以内的中文摘要，列出3-5个关键变化点。",
        agent=researcher,
    )

analysis_task = Task(
        description="基于研究员的摘要，分析中小型银行在落地FRTB IMA时面临的主要挑战，并给出2-3个实操建议。",
        expected_output="一份200字以内的中文分析，包含挑战和建议。",
        agent=analyst,
        context=[research_task],  # 这个 Task 依赖上一个 Task 的输出
    )

# ── 组建 Crew ──────────────────────────────────────────

crew = Crew(
        agents=[researcher, analyst],
        tasks=[research_task, analysis_task],
        process=Process.sequential,  # 顺序执行
        verbose=True,
    )

# ── 启动！ ──────────────────────────────────────────────

result = crew.kickoff()
print("\n" + "="*50)
print("最终输出：")
print("="*50)
print(result)