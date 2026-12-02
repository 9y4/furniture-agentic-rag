# Day 9 - LangChain, LangGraph and Agentic RAG

## What I Did
I extended my previous RAG application using
LangChain and LangGraph.

I added two tools: RAG Search and Product Lookup,
and allowed the LLM to select the appropriate tools
through conditional routing.

## Observations
The agent correctly answered all four test questions
and used both tools when required.

I faced a SQLite threading issue and resolved it
by enabling cross-thread access.

## What I Learned
I learned how to build tool-based agents,
manage graph workflows, and implement
conditional routing using LangGraph.
