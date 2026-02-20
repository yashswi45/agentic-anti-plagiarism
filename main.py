import os
from dotenv import load_dotenv
from crew import AntiPlagiarismCrew

# Load API keys from .env
load_dotenv()


def run():
    # 1. The Raw Input
    raw_text = """
    Agentic AI refers to artificial intelligence systems that exhibit agency. 
    They can perceive their environment, make decisions, and take actions to achieve specific goals.
    Unlike traditional AI that just answers prompts, agentic AI can work autonomously.
    """

    # 2. Map your dynamic variables to the YAML placeholders
    inputs = {
        'raw_text': raw_text,
        'target_language': 'German',
        'target_tone': 'Academic and Professional'
    }

    print("Kicking off the Anti-Plagiarism Crew...")

    # 3. Execute the crew
    result = AntiPlagiarismCrew().crew().kickoff(inputs=inputs)

    print("\n\n######################")
    print("## FINAL OUTPUT")
    print("######################\n")
    print(result)


if __name__ == "__main__":
    run()

