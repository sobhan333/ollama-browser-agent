import asyncio
from browser_use import Agent, ChatOllama

async def run_agent(task_instruction: str):
    # 1. Connect to your local Qwen 8B model via Ollama
    llm = ChatOllama(
        model="qwen3:8b",  # Adjust tag to "qwen3:8b" if that is your local name
        ollama_options={
            "num_ctx": 16384,  # Fits within 8GB VRAM without swapping
            "temperature": 0.0
        }
    )

    # 2. Configure the agent with vision disabled
    agent = Agent(
        task=task_instruction,
        llm=llm,
        use_vision=False,      # Prevents 400 multimodal errors on text-only models
        max_steps=10
    )

    print("\n[+] Launching browser and executing task...")
    result = await agent.run()
    
    print("\n=== Result ===")
    print(result.final_result())
    print("=" * 14 + "\n")

def main():
    print("--- Local Browser Agent Terminal (Qwen 8B) ---")
    print("Type your instruction and press Enter. Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            task = input("Enter task > ").strip()
            if not task:
                continue
            if task.lower() in ["exit", "quit", "q"]:
                print("Exiting agent session.")
                break

            asyncio.run(run_agent(task))

        except KeyboardInterrupt:
            print("\nSession interrupted. Exiting.")
            break

if __name__ == "__main__":
    main()