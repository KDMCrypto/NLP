import argparse

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.agents import AgentExecutor, create_openai_tools_agent
from langchain_openai import ChatOpenAI

from .config import (
    API_KEY,
    BASE_URL,
    ENABLE_THINKING,
    MAX_HISTORY,
    MAX_STEPS,
    MAX_TOKENS,
    MODEL,
    TEMPERATURE,
    TIMEOUT,
)
from .tools import fetch_url, reset_fetch_budget

SYSTEM_PROMPT = (
    "Ты умный ассистент, работающий полностью локально. "
    "У тебя есть один тул fetchURL: он скачивает страницу по адресу и возвращает её текст. "
    "Если пользователь спрашивает о содержимом страницы или даёт ссылку — вызывай fetchURL, "
    "а не пытайся ответить по памяти. Не выдумывай содержимое страниц. "
    "Если тул вернул BINARY_CONTENT, не открывай ту же ссылку снова: подумай ещё раз "
    "и выбери текстовую страницу либо объясни ограничение. Отвечай на языке пользователя."
)


def create_model():
    return ChatOpenAI(
        model=MODEL,
        base_url=BASE_URL,
        api_key=API_KEY,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        timeout=TIMEOUT,
        # без этого Qwen3 уходит в длинные размышления
        extra_body={"chat_template_kwargs": {"enable_thinking": ENABLE_THINKING}},
    )


def create_agent():
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ]
    )
    agent = create_openai_tools_agent(create_model(), [fetch_url], prompt)
    return AgentExecutor(agent=agent, tools=[fetch_url], max_iterations=MAX_STEPS)


def trim_history(history):
    if len(history) > MAX_HISTORY:
        history[:] = history[-MAX_HISTORY:]


def ask(executor, history, question):
    reset_fetch_budget()
    try:
        result = executor.invoke({"input": question, "chat_history": history})
    except Exception as error:
        return f"Ошибка при обращении к модели: {error}"
    answer = result["output"]
    history.append(HumanMessage(content=question))
    history.append(AIMessage(content=answer))
    trim_history(history)
    return answer


def main():
    parser = argparse.ArgumentParser(
        description="Клиент к локальному vLLM с тулом fetchURL"
    )
    parser.add_argument("--ask", "-a", metavar="TEXT", help="задать один вопрос и выйти")
    args = parser.parse_args()

    executor = create_agent()
    history = []

    if args.ask:
        print(ask(executor, history, args.ask))
        return

    print(f"Модель: {MODEL}  @  {BASE_URL}")
    print("Задайте вопрос, /reset — очистить историю, /quit — выход.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question in ("/quit", "/exit", "quit", "exit"):
            break
        if question == "/reset":
            history.clear()
            print("История очищена.")
            continue
        print(f"\n{ask(executor, history, question)}")


if __name__ == "__main__":
    main()
