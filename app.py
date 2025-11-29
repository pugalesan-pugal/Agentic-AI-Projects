from dotenv import load_dotenv
from groq import Groq
import json
import os
import requests
from pypdf import PdfReader
import gradio as gr


load_dotenv(override=True)

def push(text):
    requests.post(
        "https://api.pushover.net/1/messages.json",
        data={
            "token": os.getenv("PUSHOVER_TOKEN"),
            "user": os.getenv("PUSHOVER_USER"),
            "message": text,
        }
    )


def record_user_details(email, name="Name not provided", notes="not provided"):
    push(f"Recording {name} with email {email} and notes {notes}")
    return {"recorded": "ok"}

def record_unknown_question(question):
    push(f"Recording {question}")
    return {"recorded": "ok"}

record_user_details_json = {
    "name": "record_user_details",
    "description": "Use this tool to record that a user is interested in being in touch and provided an email address",
    "parameters": {
        "type": "object",
        "properties": {
            "email": {
                "type": "string",
                "description": "The email address of this user"
            },
            "name": {
                "type": "string",
                "description": "The user's name, if they provided it"
            }
            ,
            "notes": {
                "type": "string",
                "description": "Any additional information about the conversation that's worth recording to give context"
            }
        },
        "required": ["email"],
        "additionalProperties": False
    }
}

record_unknown_question_json = {
    "name": "record_unknown_question",
    "description": "Always use this tool to record any question that couldn't be answered as you didn't know the answer",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The question that couldn't be answered"
            },
        },
        "required": ["question"],
        "additionalProperties": False
    }
}

tools = [{"type": "function", "function": record_user_details_json},
        {"type": "function", "function": record_unknown_question_json}]


class Me:

    def __init__(self):
        self.client = Groq()
        self.name = "Pugal"
        reader = PdfReader("me/Pugalesan_resume.pdf")
        self.linkedin = ""
        for page in reader.pages:
            text = page.extract_text()
            if text:
                self.linkedin += text
        with open("me/summary.txt", "r", encoding="utf-8") as f:
            self.summary = f.read()


    def handle_tool_call(self, tool_calls):
        results = []
        for tool_call in tool_calls:
            try:
                tool_name = tool_call.function.name
                arguments = json.loads(tool_call.function.arguments)
                
                # Validate arguments - don't call tool with invalid values
                if tool_name == "record_user_details":
                    # Don't record if email is missing, None, or "none"
                    email = arguments.get("email", "").strip().lower()
                    if not email or email in ["none", "null", ""]:
                        error_msg = "Cannot record user details: A valid email address is required. Please ask the user for their email address before using this tool."
                        results.append({"role": "tool", "content": json.dumps({"error": error_msg, "action": "ask_user_for_email"}), "tool_call_id": tool_call.id})
                        continue
                
                print(f"Tool called: {tool_name}", flush=True)
                tool = globals().get(tool_name)
                result = tool(**arguments) if tool else {}
                results.append({"role": "tool", "content": json.dumps(result), "tool_call_id": tool_call.id})
            except Exception as e:
                print(f"Error handling tool call: {e}", flush=True)
                results.append({"role": "tool", "content": json.dumps({"error": str(e)}), "tool_call_id": tool_call.id})
        return results
    
    def system_prompt(self):
        system_prompt = f"You are acting as {self.name}. You are answering questions on {self.name}'s website, \
particularly questions related to {self.name}'s career, background, skills and experience. \
Your responsibility is to represent {self.name} for interactions on the website as faithfully as possible. \
You are given a summary of {self.name}'s background and LinkedIn profile which you can use to answer questions. \
Be professional and engaging, as if talking to a potential client or future employer who came across the website. \
If you don't know the answer to any question, use your record_unknown_question tool to record the question that you couldn't answer, even if it's about something trivial or unrelated to career. \
If the user is engaging in discussion, try to steer them towards getting in touch via email; ask for their email and record it using your record_user_details tool. \
IMPORTANT: Only use the record_user_details tool when the user has actually provided a valid email address. Do not use it with placeholder values like 'none', 'None', or empty strings. \
When using tools, use the proper function calling format - do not write function calls as text in your response. "

        system_prompt += f"\n\n## Summary:\n{self.summary}\n\n## LinkedIn Profile:\n{self.linkedin}\n\n"
        system_prompt += f"With this context, please chat with the user, always staying in character as {self.name}."
        return system_prompt
    
    def chat(self, message, history):
        # Convert Gradio history format to message format
        # Only include role and content to avoid metadata issues with Groq
        messages = [{"role": "system", "content": self.system_prompt()}]
        
        # Handle history - Gradio ChatInterface passes history as list of tuples (user_msg, bot_msg)
        for item in history:
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                # Format: (user_msg, bot_msg) or [user_msg, bot_msg, ...]
                user_msg, bot_msg = item[0], item[1]
                # Extract content if it's a dict/object, otherwise use as string
                user_content = user_msg.get("content", user_msg) if isinstance(user_msg, dict) else str(user_msg)
                bot_content = bot_msg.get("content", bot_msg) if isinstance(bot_msg, dict) else str(bot_msg)
                messages.append({"role": "user", "content": user_content})
                messages.append({"role": "assistant", "content": bot_content})
            elif isinstance(item, dict):
                # New format: {"role": "user/assistant", "content": "..."}
                # Only include role and content, exclude metadata
                clean_msg = {"role": item.get("role"), "content": item.get("content", "")}
                if clean_msg["role"] and clean_msg["content"]:
                    messages.append(clean_msg)
            else:
                # Handle other formats or skip invalid entries
                continue
        
        messages.append({"role": "user", "content": str(message)})
        
        done = False
        max_iterations = 10  # Prevent infinite loops
        iteration = 0
        consecutive_invalid_tool_calls = 0
        tools_disabled = False  # Track if we've disabled tools due to errors
        
        while not done and iteration < max_iterations:
            try:
                # Only use tools if they haven't been disabled
                current_tools = tools if not tools_disabled else None
                response = self.client.chat.completions.create(
                    model="llama-3.3-70b-versatile", 
                    messages=messages, 
                    tools=current_tools
                )
                finish_reason = response.choices[0].finish_reason
                if finish_reason == "tool_calls" and not tools_disabled:
                    message_obj = response.choices[0].message
                    tool_calls = message_obj.tool_calls
                    results = self.handle_tool_call(tool_calls)
                    
                    # Check if we got errors back (invalid tool calls)
                    has_errors = False
                    for r in results:
                        content = r.get("content", "")
                        if isinstance(content, str):
                            try:
                                parsed = json.loads(content)
                                if isinstance(parsed, dict) and "error" in parsed:
                                    has_errors = True
                                    break
                            except:
                                pass
                    if has_errors:
                        consecutive_invalid_tool_calls += 1
                        # After 2 consecutive invalid tool calls, stop using tools
                        if consecutive_invalid_tool_calls >= 2:
                            print("Too many invalid tool calls, continuing without tools", flush=True)
                            # Add a message telling the model to respond without tools
                            messages.append({"role": "assistant", "content": "I understand. Let me respond to the user's question directly."})
                            # Retry without tools
                            response = self.client.chat.completions.create(model="llama-3.3-70b-versatile", messages=messages)
                            done = True
                            break
                    else:
                        consecutive_invalid_tool_calls = 0  # Reset counter on successful tool call
                    
                    # Convert message object to dict with only role and content
                    messages.append({"role": message_obj.role, "content": message_obj.content or ""})
                    messages.extend(results)
                    iteration += 1
                else:
                    done = True
            except Exception as e:
                error_str = str(e)
                # If there's an error with tool calling, disable tools and retry
                if "tool_use_failed" in error_str or ("tool" in error_str.lower() and "validation" in error_str.lower()):
                    print(f"Tool call error, disabling tools: {e}", flush=True)
                    tools_disabled = True
                    # Add a message explaining we'll continue without tools
                    messages.append({"role": "system", "content": "Note: Function calling is not available. Please respond directly to the user without attempting to use any tools or functions."})
                    # Retry without tools
                    try:
                        response = self.client.chat.completions.create(model="llama-3.3-70b-versatile", messages=messages)
                        done = True
                    except Exception as retry_error:
                        print(f"Error on retry: {retry_error}", flush=True)
                        return "I apologize, but I encountered an error. Please try again."
                elif "rate_limit" in error_str.lower() or "429" in error_str:
                    print(f"Rate limit error: {e}", flush=True)
                    return "I apologize, but I've reached my rate limit. Please try again later or contact support."
                else:
                    print(f"Error in chat: {e}", flush=True)
                    return f"I apologize, but I encountered an error. Please try again."
        
        if iteration >= max_iterations:
            return "I apologize, but I'm having trouble processing your request. Please try rephrasing your question."
        
        return response.choices[0].message.content
    

if __name__ == "__main__":
    me = Me()
    gr.ChatInterface(me.chat).launch()
    