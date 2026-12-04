from agents.research_agent import ResearchAgent


def main():
    print("ResearchOS elindult.")
    print("Írd be a kutatási kérdésedet.")
    print("Kilépéshez írd be: exit")
    print()

    agent = ResearchAgent()

    while True:
        question = input("Kérdés: ")

        if question.lower() == "exit":
            print("ResearchOS leállítva.")
            break

        answer = agent.ask(question)

        print()
        print("Válasz:")
        print(answer)
        print()


if __name__ == "__main__":
    main()
