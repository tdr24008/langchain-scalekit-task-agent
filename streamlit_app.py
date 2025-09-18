import os
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage

# Import only what's needed to create the agent without interactive prompts
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from main import user_name, connection_names, actions

load_dotenv()

st.set_page_config(page_title="Tool-calling Agent", page_icon="🤖")

st.title("Conversational Tool-calling Agent")

st.sidebar.header("Authorization")
if st.sidebar.button("Show authorization links"):
    for conn in connection_names:
        link = actions.get_authorization_link(identifier=user_name, connection_name=conn)
        st.sidebar.write(f"🔗 {conn}: {link.link}")

st.sidebar.info("Authorize each connection in a new tab, then return here.")

if 'agent' not in st.session_state:
    st.session_state.agent = None
    # messages passed to the agent must be HumanMessage/AIMessage objects
    st.session_state.chat_history_messages = []
    # simple display history for rendering
    st.session_state.chat_history = []


def create_agent_no_prompt():
    """Create the LangChain agent but skip the interactive auth prompts (for Streamlit)."""
    llm = ChatOpenAI(
        model="gpt-4o",
        temperature=0.1,
        api_key=os.getenv("OPENAI_API_KEY"),
    )

    # Assume authorization already done via the links shown in the sidebar
    scalekit_tools = actions.langchain.get_tools(
        identifier=user_name,
        connection_names=connection_names,
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         """
         You are a helpful conversational assistant with access to tools.
         You can have normal conversations with users AND help them with queries that need tool access.
        """),
        ("placeholder", "{chat_history}"),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])

    agent = create_tool_calling_agent(llm, scalekit_tools, prompt)

    agent_executor = AgentExecutor(
        agent=agent,
        tools=scalekit_tools,
        verbose=False,
        handle_parsing_errors=True,
    )

    return agent_executor


# Use Streamlit chat UI if available; fallback to text_input with submit
if hasattr(st, "chat_input"):
    user_prompt = st.chat_input("Type your message and press Enter")
else:
    user_prompt = st.text_input("You:")

if user_prompt is not None and user_prompt != "":
    if st.session_state.agent is None:
        st.session_state.agent = create_agent_no_prompt()

    with st.spinner("Thinking..."):
        response = st.session_state.agent.invoke({
            "input": user_prompt,
            "chat_history": st.session_state.chat_history_messages,
        })
        agent_response = response.get("output")
        st.session_state.chat_history_messages.extend([
            HumanMessage(content=user_prompt),
            AIMessage(content=agent_response),
        ])
        st.session_state.chat_history.append({"user": user_prompt, "agent": agent_response})



if st.session_state.chat_history:
    for turn in st.session_state.chat_history:
        if hasattr(st, "chat_message"):
            st.chat_message("user").write(turn["user"])
            st.chat_message("assistant").write(turn["agent"])
        else:
            st.markdown(f"**You:** {turn['user']}")
            st.markdown(f"**Agent:** {turn['agent']}")
