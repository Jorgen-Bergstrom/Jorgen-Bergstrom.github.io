---
date: '2026-12-17T00:00:00-05:00'
draft: false
title: 'Build a Tool-Calling AI Agent From Scratch in About 150 Lines of Python'
description: 'Skip the agent frameworks: build a working tool-calling loop in plain Python against a local Qwen4 model, and see exactly how the messages move.'
author: 'Jorgen Bergstrom'
tags: ['AI', 'Agents', 'Python', 'llama.cpp', 'Local LLM']
categories: ['Local LLM']
bluesky: true
bluesky_image: '/tool_calling_agent_cover.webp'
---

## Introduction

Most people encounter AI agents through tools like `pi`, `opencode`, `Claude
Code`, or `Codex CLI`: you give the AI agent a prompt, it calls the LLM, it calls 
tools, and it keeps going until the task is done. Behind the scenes, that behavior can be
orchestrated by an agent framework such as LangChain, LangGraph, CrewAI, or the
OpenAI Agents SDK.

Agent Frameworks are convenient, but they hide the core idea. Underneath the
orchestration, a tool-calling agent is a small loop: send messages to a model,
let it request a tool, run the tool, append the result, and repeat until the
model answers in plain text.

To illustrate how easy it is to code that, I built one without any framework. The
full code is in the [Agent_from_Scratch repository](https://github.com/Jorgen-Bergstrom/Agent_from_Scratch).
It's plain Python plus an OpenAI-compatible chat completions client, pointed at a
local `llama.cpp` server running Qwen4. The agent loop in `agent.py` is about
140 lines; the whole runnable example is under 300 lines across three core
files: `agent.py`, `tools.py`, and `main.py`.

Here's how each piece works, followed by a complete worked example showing the
exact messages exchanged during a real run.

## The agent is a loop

The architecture fits in one diagram:

```
  ┌──────────┐     prompt       ┌─────────────┐
  │  Human   │ ──────────────▶  │             │
  │          │ ◀──────────────  │  Agent loop │
  │          │   final answer   │  calls LLM  │
  └──────────┘                  └──────┬──────┘
                                       │ calls tools?
                                       ▼
                               ┌──────────────┐
                               │  Tool        │◀── tool registry
                               │  Executor    │
                               └──────────────┘
```

Every iteration (for a given prompt) does three things:

1. Send the complete message history and tool definitions to the model.
2. If the model responds with tool calls, execute them, append the results to
   the history, and loop.
3. If the model responds with text and no tool calls, return that as the final
   answer.

A `max_iterations` limit stops a confused model from looping forever. That's
the entire control flow.

## Tools: a JSON Schema and a local function

A tool in this project is a dictionary with a name, a description, a JSON
Schema for its arguments, and a Python callable:

```python
TOOLS = [
    {
        "name": "calculator",
        "description": (
            "Evaluate a mathematical expression. "
            "Supports +, -, *, /, **, sqrt(), sin(), cos(), log(), pi, e."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The mathematical expression to evaluate.",
                },
            },
            "required": ["expression"],
        },
        "func": _calculator,
    },
    # ... get_current_time
]
```

The model only sees the metadata, never the callable. Before sending tools to
the API, we strip `func` out:

```python
def get_tool_definitions(tools: list[dict]) -> list[dict]:
    return [
        {k: v for k, v in t.items() if k != "func"}
        for t in tools
    ]
```

The agent then wraps each definition in the format the OpenAI-compatible API
expects:

```python
@staticmethod
def _tool_payload(tools: list[dict]) -> list[dict]:
    return [
        {"type": "function", "function": tool}
        for tool in get_tool_definitions(tools)
    ]
```

On the execution side, the agent looks up the tool by name, verifies that the
arguments are an object, and calls the Python function:

```python
def execute_tool(tool_name: str, arguments: dict) -> str:
    tool = get_tool(tool_name)
    if tool is None:
        return f"Error: unknown tool '{tool_name}'"
    if not isinstance(arguments, dict):
        return f"Error: arguments for '{tool_name}' must be an object"

    try:
        return str(tool["func"](**arguments))
    except TypeError as exc:
        return f"Error: invalid arguments for '{tool_name}': {exc}"
    except Exception as exc:
        return f"Error executing '{tool_name}': {exc}"
```

Errors are returned as strings instead of raised exceptions. The model sees the
failure on the next turn and can retry with different arguments or explain the
problem to the user.

## Sending the right messages

The system prompt is defined in `main.py` and passed into the `Agent`
constructor. It is short because the tool schemas are sent separately by the
API:

```python
system_prompt = (
    "You are a helpful assistant with access to tools. "
    "Use the available tools when you need to calculate something "
    "or look up the current time. When you have enough information "
    "to answer the user's question, respond concisely and directly."
)
```

Each query starts with two messages:

```python
def _build_messages(self, user_input: str) -> list[dict]:
    return [
        {"role": "system", "content": self.system_prompt},
        {"role": "user", "content": user_input},
    ]
```

The tools travel alongside the messages in the API request's `tools` field.

## The loop

Each iteration (for the provided prompt) calls the model with the message history and tool definitions,
then checks whether the assistant message contains `tool_calls`:

```python
response = self.client.chat.completions.create(
    model=self.model,
    messages=messages,
    tools=tool_payload,
    temperature=0.0,  # Deterministic tool selection
)
assistant_msg = response.choices[0].message
assistant_text = (assistant_msg.content or "").strip()
tool_calls = assistant_msg.tool_calls or []

if not tool_calls:
    return assistant_text
```

If there are tool calls, the agent records the assistant message (including its
`tool_calls`) and runs each requested tool. Each result is appended as a
`role: "tool"` message with the matching `tool_call_id`:

```python
messages.append({
    "role": "assistant",
    "content": assistant_msg.content or "",
    "tool_calls": [
        {
            "id": tc.id,
            "type": "function",
            "function": {
                "name": tc.function.name,
                "arguments": tc.function.arguments,
            },
        }
        for tc in tool_calls
    ],
})

for tc in tool_calls:
    raw_arguments = tc.function.arguments or "{}"
    try:
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError as exc:
        result = f"Error: invalid JSON arguments: {exc}"
    else:
        if not isinstance(arguments, dict):
            result = "Error: arguments must be a JSON object"
        else:
            result = execute_tool(tc.function.name, arguments)

    messages.append({
        "role": "tool",
        "tool_call_id": tc.id,
        "content": result,
    })
```

There are two protocol details that matter here:

- The assistant message is appended **once**, containing every tool call in the
  turn. Each tool result then references its own call by `id`.
- The `tool_call_id` on each tool message must match the `id` from the
  assistant's `tool_calls`. Strict OpenAI-compatible servers reject unmatched
  tool messages.

After the tool messages are added, the loop starts the next iteration and sends
the updated history back to the model.

## A complete worked example

Consider this query:

```
What is the current UTC time, and what is sqrt(144) + 2**3?
```

The model can't know the current time, and it should use the calculator tool
rather than guessing. Here is the actual terminal output from the local Qwen4
run:

(1) The user provides the following prompt to the agent:
"What is the current UTC time, and what is sqrt(144) + 2**3?"

(2) The agent sends the following to the LLM:
- The system prompt and user prompt as separate messages in the `messages` array
- The JSON schema defining the supported tool calls

(3) The LLM responds with two tool call requests.

```
  -> get_current_time({})
  -> calculator({"expression":"sqrt(144) + 2**3"})
```

(4) The agent executes the tool calls, and then sends the following
back to the LLM:
- The system prompt and user prompt as separate messages in the `messages` array
- The JSON schema defining the supported tool calls
- The tool call requests
- The results from the tool call requests

(5) The LLM then returns the final answer:
The current UTC time is **2026-12-17 01:23:59 UTC**, and **sqrt(144) + 2³ = 20** (since √144 = 12 and 2³ = 8).

Here's the output from running the Python code:

```
[You] What is the current UTC time, and what is sqrt(144) + 2**3?

--- Iteration 1 ---
[LLM] requested 2 tool call(s)
  -> get_current_time({})
  <- 2026-12-17 01:23:59 UTC
  -> calculator({"expression":"sqrt(144) + 2**3"})
  <- 20.0

--- Iteration 2 ---
[LLM] The current UTC time is **2026-12-17 01:23:59 UTC**, and **sqrt(144) + 2³ = 20** (since √144 = 12 and 2³ = 8).

[Agent] Final response:
The current UTC time is **2026-12-17 01:23:59 UTC**, and **sqrt(144) + 2³ = 20** (since √144 = 12 and 2³ = 8).
```

To see why it works, here is what the message history looks like after
iteration 1 (some content abbreviated, and call IDs shortened):

```json
[
  {
    "role": "system",
    "content": "You are a helpful assistant with access to tools..."
  },
  {
    "role": "user",
    "content": "What is the current UTC time, and what is sqrt(144) + 2**3?"
  },
  {
    "role": "assistant",
    "content": "",
    "tool_calls": [
      {
        "id": "call_1",
        "type": "function",
        "function": {
          "name": "get_current_time",
          "arguments": "{}"
        }
      },
      {
        "id": "call_2",
        "type": "function",
        "function": {
          "name": "calculator",
          "arguments": "{\"expression\":\"sqrt(144) + 2**3\"}"
        }
      }
    ]
  },
  {
    "role": "tool",
    "tool_call_id": "call_1",
    "content": "2026-12-17 01:23:59 UTC"
  },
  {
    "role": "tool",
    "tool_call_id": "call_2",
    "content": "20.0"
  }
]
```

That list and the tool schemas is exactly what the model receives on
iteration 2. It now has the two facts it was missing, so it writes a plain-text
answer and returns no tool calls. The loop ends and hands that text back to the
caller.

## Running it locally

The CLI targets a local `llama.cpp` server by default. In this case I used a Qwen4 LLM,
and then ran the example using:

```bash
.venv/bin/python main.py "What is 2**10 + sin(pi/4)?"
```

The model name and base URL are set at the top of `main()` in `main.py`; edit
them there if your server differs. If `OPENAI_BASE_URL` is set in the
environment, it overrides the default base URL. Any OpenAI-compatible endpoint
that supports tool calls works the same way.

## Keeping the calculator safe without `eval()`

The calculator tool lets the model write expressions, so it needs a real
boundary. Python's `eval()` is not a safe approach.
In this case, 
`tools.py` uses the small `simpleeval` library instead. It receives only two
names (`pi`, `e`) and a short whitelist of math functions, so `__import__`,
`open`, attribute access, and other Python features are unavailable:

```python
def _calculator(expression: str) -> str:
    names = {"pi": math.pi, "e": math.e}
    functions = {
        "abs": abs, "round": round, "min": min, "max": max, "sum": sum,
        "pow": pow, "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
        "tan": math.tan, "log": math.log, "log10": math.log10,
    }
    try:
        return str(simple_eval(expression, names=names, functions=functions))
    except Exception as exc:
        return f"Error: {exc}"
```

That adds one small dependency, but keeps the tutorial focused on the agent
loop instead of hand-rolling an expression parser.

## What this agent leaves out

This is a teaching implementation, not a production agent runtime. The gaps are
useful to understand:

- **Real external tools.** The two bundled tools are local and self-contained:
  a restricted calculator and a clock. A web-search or database tool would
  follow the same registry pattern with an HTTP call inside `func`.
- **Memory across queries.** Each `Agent.run()` starts a fresh message list.
  There is no persistence, summarization, or context management.
- **Streaming, retries, and accounting.** The loop makes a single blocking
  request per turn, with no retry logic, token counting, or cost tracking.
- **An evaluation harness.** The offline tests use a fake client to verify the
  loop deterministically: tool results use the matching `tool_call_id`, multiple
  calls produce multiple tool messages, invalid JSON arguments are reported back
  to the model, and the calculator rejects code-execution attempts. Testing
  agent behavior against a real model is a separate and much larger problem.

## The takeaway

Frameworks become valuable when you need durability, tracing, retries, and many
integrations. But the core idea of a tool-calling agent fits in a single small
loop: a registry of tool schemas and functions, a message history, and an API
that knows how to return structured `tool_calls`.

Building that loop yourself against a local model makes the behavior much less
mysterious. You can see exactly what the model was told, what it asked for,
what ran, and what came back. The complete example lives in `agent.py`,
`tools.py`, `main.py`, and `tests/test_agent.py`.
