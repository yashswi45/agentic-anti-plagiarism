from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai import LLM
import os

# # 1. Import CrewAI's native tool wrapper and the NEW Langchain Tavily package

# 1. Use the correct new class name: TavilySearch
from crewai.tools import tool
from langchain_tavily import TavilySearch

# 2. Update the wrapper to use TavilySearch
@tool("Web Search Tool")
def web_search_tool(query: str) -> str:
    """Search the open web for snippets of text to verify originality and find sources."""
    search = TavilySearch(max_results=3)
    return str(search.invoke(query))


@CrewBase
class AntiPlagiarismCrew():
    """AntiPlagiarism multi-agent crew"""

    agents_config = 'config/agents.yaml'
    tasks_config = 'config/tasks.yaml'

    def __init__(self):
        # Swapped to a lighter, faster model with higher rate limits
        self.llm = LLM(
            model="groq/llama-3.1-8b-instant",
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0.7
        )

        self.search_tool = web_search_tool

    @agent
    def detective(self) -> Agent:
        return Agent(
            config=self.agents_config['detective'],
            tools=[self.search_tool],  # The agent will now use the native wrapper
            llm=self.llm,
            verbose=True
        )

    @agent
    def wordsmith(self) -> Agent:
        return Agent(
            config=self.agents_config['wordsmith'],
            llm=self.llm,
            verbose=True
        )

    @agent
    def judge(self) -> Agent:
        return Agent(
            config=self.agents_config['judge'],
            llm=self.llm,
            verbose=True
        )

    @task
    def detection_task(self) -> Task:
        return Task(
            config=self.tasks_config['detection_task'],
            agent=self.detective()
        )

    @task
    def rewriting_task(self) -> Task:
        return Task(
            config=self.tasks_config['rewriting_task'],
            agent=self.wordsmith()
        )

    @task
    def qa_task(self) -> Task:
        return Task(
            config=self.tasks_config['qa_task'],
            agent=self.judge()
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True
        )
