import dotenv

dotenv.load_dotenv()
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain_tavily import TavilySearch

def get_weather(city: str) -> dict:
    """get the current weather for a city.
    Arg:
      city: the name of the city
    """
    return {'city': city, 'weather': 'sunny, 22C'}

search_tool = TavilySearch()

class Agent:
    def __init__(self):
        self.llm = ChatGroq(
            model='openai/gpt-oss-20b',
            temperature=0.5
        )

        self.messages = [
            SystemMessage(content='Give short answers, use the provided tools whenever needed')
        ]

        # Use create_react_agent for tool calling
        self.agent = create_agent(
            model=self.llm,
            tools=[
                get_weather,
                search_tool
            ]
        )
        self.iteration = 0

    def chat_loop(self):
        while True:
            self.iteration += 1

            user_input = input(
                'Ask something: (type "q" to terminate): ').strip()

            if user_input.lower() == 'q':
                print('Good luck')
                break

            self.messages.append(HumanMessage(content=user_input))

            # Invoke the agent with the message history
            response = self.agent.invoke({"messages": self.messages})

            # Append the final AI response to maintain history
            self.messages.append(response["messages"][-1])

            print(response["messages"][-1].content)


def main():
    agent = Agent()
    agent.chat_loop()


if __name__ == '__main__':
    main()