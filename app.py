"""Streamlit front end for the LangGraph chatbot, with human-in-the-loop approval.

Streamlit re-runs this whole file, top to bottom, on every click or message.
Two stores keep things alive between runs:

  st.session_state      -> what the UI shows (lost on browser refresh)
      "thread_id"        the conversation currently open
      "message_history"  [{"role": ..., "content": ...}] for the open conversation
      "chat_threads"     every thread ID the checkpointer knows about
      "thread_titles"    thread_id -> sidebar label, worked out once and cached
      "indexed_files"    {filename: size} already sent to the RAG backend
      "pending_hitl"     {"thread_id": ..., "prompt": ...} awaiting approval

  LangGraph checkpointer -> the real conversation memory AND the interrupt state

The checkpointer is the source of truth for a pending approval; "pending_hitl"
is only a cached copy for drawing the panel, refreshed by sync_pending_interrupt
on every rerun. That is what makes an approval survive a browser refresh.

Read main() at the bottom first; it is the map of the whole app.

Document upload needs Streamlit >= 1.43 for st.chat_input(accept_file=...).
"""

import tempfile
import uuid
from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from backend import chatbot, get_all_threads, ingest_rag_document

# File types the uploader will accept
ACCEPTED_FILE_TYPES = ["pdf"]

# =============================================================================
# 1. Backend helpers (everything that talks to LangGraph lives here)
# =============================================================================

def new_thread_id():
    """Return a unique ID for a new conversation."""
    return str(uuid.uuid4())


def thread_config(thread_id, run_name="chat_trace"):
    """Build the config LangGraph needs to find a conversation's memory."""
    return {
        "configurable": {"thread_id": thread_id},
        "metadata": {"thread_id": thread_id},
        "run_name": run_name,
    }


def to_ui_messages(lc_messages):
    """Convert LangChain messages into the dicts the UI displays.

    Keeps user and AI messages only. Tool messages are skipped, and so are
    AI messages with no text (the ones that only carry a tool call), which
    would otherwise show up as empty chat bubbles.
    """
    ui_messages = []
    for message in lc_messages:
        if isinstance(message, HumanMessage):
            role = "user"
        elif isinstance(message, AIMessage):
            role = "assistant"
        else:
            continue

        if not message.content:
            continue

        ui_messages.append({"role": role, "content": message.content})
    return ui_messages


def load_conversation(thread_id):
    """Fetch a saved conversation from the checkpointer, ready for the UI."""
    state = chatbot.get_state(config=thread_config(thread_id))
    return to_ui_messages(state.values.get("messages", []))


def get_pending_interrupt(thread_id):
    """Return the thread's unresolved interrupt, or None.

    LangGraph versions differ on where interrupts live: some expose them on the
    state snapshot, others only on its tasks, so both are checked. A brand new
    thread has no checkpoint at all, which is why the whole thing is guarded.
    """
    try:
        snapshot = chatbot.get_state(thread_config(thread_id))
    except Exception:
        return None

    direct = getattr(snapshot, "interrupts", ()) or ()
    if direct:
        return direct[0]

    for task in getattr(snapshot, "tasks", ()) or ():
        task_interrupts = getattr(task, "interrupts", ()) or ()
        if task_interrupts:
            return task_interrupts[0]

    return None


def ingest_document(uploaded_file):
    """Write one uploaded file to a temp path and hand it to the RAG backend.

    Streamlit gives an UploadedFile (an in-memory buffer with a .name), while
    most loaders want a path on disk, so the bytes are written out first.

    If your ingest_rag_document takes the file object or raw bytes instead of
    a path, this is the single line to change.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / uploaded_file.name
        path.write_bytes(uploaded_file.getvalue())
        return ingest_rag_document(str(path))


def stream_graph(payload, thread_id, run_name="chat_trace",
                 on_tool_start=None, on_tool_end=None):
    """Run the graph and yield the reply as it arrives.

    One function serves both paths, because they differ only in the payload:

        {"messages": [HumanMessage(...)]}   a new user message
        Command(resume="yes")               continuing after an approval

    Only AI text is yielded. Tool activity goes to the two callbacks instead,
    so this function never has to know how the UI wants to draw it:

        on_tool_start(name)          the model has asked for a tool
        on_tool_end(name, result)    the tool has returned

    Debug tip: add `print(type(chunk).__name__, metadata.get("langgraph_node"))`
    inside the loop to see exactly what the graph is emitting.
    """
    stream = chatbot.stream(
        payload,
        config=thread_config(thread_id, run_name),
        stream_mode="messages",
    )

    announced = set()   # tools already passed to on_tool_start

    for chunk, metadata in stream:

        # A tool has finished and handed back its result
        if isinstance(chunk, ToolMessage):
            name = getattr(chunk, "name", "tool")
            if on_tool_end is not None:
                on_tool_end(name, chunk.content)
            continue

        if not isinstance(chunk, AIMessage):
            continue

        # The model is asking for a tool. The name arrives in the first chunk
        # of the call, so announce each name only once.
        for call in getattr(chunk, "tool_call_chunks", None) or []:
            name = call.get("name")
            if name and name not in announced:
                announced.add(name)
                if on_tool_start is not None:
                    on_tool_start(name)

        # Ordinary reply text
        if chunk.content:
            yield chunk.content


# =============================================================================
# 2. Session state (everything that changes st.session_state lives here)
# =============================================================================

def init_session_state():
    """Create the session keys on the very first run; do nothing afterwards."""
    if "message_history" not in st.session_state:
        st.session_state["message_history"] = []
    if "thread_id" not in st.session_state:
        st.session_state["thread_id"] = new_thread_id()
    if "chat_threads" not in st.session_state:
        st.session_state["chat_threads"] = get_all_threads()
    if "indexed_files" not in st.session_state:
        st.session_state["indexed_files"] = {}
    if "pending_hitl" not in st.session_state:
        st.session_state["pending_hitl"] = None

    add_thread(st.session_state["thread_id"])


def add_thread(thread_id):
    """Add a thread to the sidebar list, once."""
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def start_new_chat():
    """Open a fresh, empty conversation."""
    st.session_state["thread_id"] = new_thread_id()
    st.session_state["message_history"] = []
    st.session_state["pending_hitl"] = None
    add_thread(st.session_state["thread_id"])


def switch_to_thread(thread_id):
    """Open an existing conversation, with its messages and any pending approval."""
    st.session_state["thread_id"] = thread_id
    st.session_state["message_history"] = load_conversation(thread_id)
    sync_pending_interrupt(thread_id)


def remember(role, content):
    """Append one message to the open conversation's UI history."""
    if not content:
        return
    st.session_state["message_history"].append({"role": role, "content": content})


def save_pending_interrupt(thread_id, interrupt_object):
    """Cache an interrupt so the approval panel can be drawn."""
    st.session_state["pending_hitl"] = {
        "thread_id": thread_id,
        "prompt": str(interrupt_object.value),
    }


def sync_pending_interrupt(thread_id):
    """Match the cached approval to what the checkpointer actually says.

    Called on every rerun, so a pending approval reappears after a refresh and
    a stale one is cleared if the graph moved on.
    """
    interrupt = get_pending_interrupt(thread_id)

    if interrupt is not None:
        save_pending_interrupt(thread_id, interrupt)
        return

    cached = st.session_state.get("pending_hitl")
    if cached is not None and cached.get("thread_id") == thread_id:
        st.session_state["pending_hitl"] = None


def pending_for_current_thread():
    """Return the approval awaiting this conversation, or None.

    An approval belongs to the thread that raised it, so switching away from
    that conversation hides the panel rather than offering the wrong decision.
    """
    pending = st.session_state.get("pending_hitl")
    if pending and pending.get("thread_id") == st.session_state["thread_id"]:
        return pending
    return None


def index_new_files(files):
    """Ingest any file not already indexed. Returns (indexed, skipped, failed).

    Streamlit hands back the same file object on every rerun, so the
    name+size pair is used to avoid indexing the same document twice.
    """
    already = st.session_state["indexed_files"]
    indexed, skipped, failed = [], [], []

    for file in files:
        if already.get(file.name) == file.size:
            skipped.append(file.name)
            continue

        try:
            with st.spinner(f"Indexing {file.name} …"):
                ingest_document(file)
        except Exception as error:               # keep the chat alive on failure
            failed.append((file.name, str(error)))
            continue

        already[file.name] = file.size
        indexed.append(file.name)

    return indexed, skipped, failed


def get_thread_title(thread_id, max_words=4):
    """Return the first few words of a thread's first user message.

    Returns "" for a thread with no messages yet, so the sidebar can skip it.
    """
    titles = st.session_state.setdefault("thread_titles", {})
    if thread_id in titles:
        return titles[thread_id]

    try:
        state = chatbot.get_state(config=thread_config(thread_id))
    except Exception:
        return ""

    for message in state.values.get("messages", []):
        if isinstance(message, HumanMessage) and isinstance(message.content, str):
            words = message.content.split()
            title = " ".join(words[:max_words])
            if len(words) > max_words:
                title += "..."
            titles[thread_id] = title   # cache only once a real title exists
            return title

    return ""


# =============================================================================
# 3. UI (everything that draws on the page lives here)
# =============================================================================

class ToolStatus:
    """The status box shown while the model is using tools.

    The box is created on the first tool call, so a reply that uses no tools
    draws nothing at all. Later calls reuse the same box.
    """

    MAX_RESULT_CHARS = 500

    def __init__(self, opening_label=None):
        self._box = st.status(opening_label, expanded=True) if opening_label else None

    def started(self, tool_name):
        """The model has asked for a tool."""
        label = f"🔧 Using `{tool_name}` …"
        if self._box is None:
            self._box = st.status(label, expanded=True)
        else:
            self._box.update(label=label, state="running", expanded=True)

    def ended(self, tool_name, result):
        """The tool has returned; show its result inside the box."""
        if self._box is None:                 # result arrived without a start
            self._box = st.status(f"🔧 Used `{tool_name}`", expanded=True)

        text = str(result)
        if len(text) > self.MAX_RESULT_CHARS:
            text = text[: self.MAX_RESULT_CHARS] + " …"
        self._box.write(f"`{tool_name}` → {text}")

    def finish(self, label):
        """Collapse the box with a final label, if one was opened."""
        if self._box is not None:
            self._box.update(label=label, state="complete", expanded=False)


def settle_after_stream(thread_id, status):
    """Decide what happened once a stream ends: paused for approval, or done.

    Returns True if the graph is now waiting on a human.
    """
    interrupt = get_pending_interrupt(thread_id)

    if interrupt is not None:
        save_pending_interrupt(thread_id, interrupt)
        status.finish("⏸️ Waiting for human approval")
        return True

    if st.session_state.get("pending_hitl", {}) and \
            st.session_state["pending_hitl"].get("thread_id") == thread_id:
        st.session_state["pending_hitl"] = None

    status.finish("✅ Tool finished")
    return False


def render_sidebar():
    """Draw the New Chat button, the indexed documents, and the thread list."""
    st.sidebar.title("My Conversations")

    if st.sidebar.button("New Chat"):
        start_new_chat()
        st.rerun()

    render_indexed_files()

    # Newest conversation first
    for thread_id in reversed(st.session_state["chat_threads"]):
        title = get_thread_title(thread_id)

        # An empty thread has nothing to load, so don't draw a button for it
        if not title:
            continue

        if st.sidebar.button(title, key=thread_id, type="tertiary"):
            switch_to_thread(thread_id)
            st.rerun()


def render_indexed_files():
    """List the documents already sent to the RAG backend."""
    files = st.session_state["indexed_files"]
    if not files:
        return

    with st.sidebar.expander(f"📄 Documents ({len(files)})", expanded=False):
        for name in files:
            st.caption(name)
        st.caption("Indexed for this session. The store itself lives in the backend.")


def render_history():
    """Draw every message of the open conversation."""
    for message in st.session_state["message_history"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def render_approval_panel(pending):
    """Draw the approve/reject controls for a paused graph."""
    st.warning(f"🧑 Human approval required\n\n{pending['prompt']}")

    thread_id = st.session_state["thread_id"]
    approve_column, reject_column = st.columns(2)

    with approve_column:
        if st.button(
            "✅ Approve",
            key=f"approve_{thread_id}",
            type="primary",
            use_container_width=True,
        ):
            resume_after_decision("yes")

    with reject_column:
        if st.button(
            "❌ Reject",
            key=f"reject_{thread_id}",
            use_container_width=True,
        ):
            resume_after_decision("no")


def resume_after_decision(decision):
    """Send the human's answer back into interrupt() and stream what follows.

    The decision must go to the thread that raised the interrupt, which is held
    in pending_hitl rather than read from the open conversation.
    """
    pending = st.session_state.get("pending_hitl")
    if not pending:
        st.warning("There is no pending action to approve or reject.")
        return

    thread_id = pending["thread_id"]

    try:
        with st.chat_message("assistant"):
            status = ToolStatus("🔄 Resuming …")
            reply = st.write_stream(
                stream_graph(
                    Command(resume=decision),
                    thread_id,
                    run_name="hitl_resume_trace",
                    on_tool_start=status.started,
                    on_tool_end=status.ended,
                )
            )
            settle_after_stream(thread_id, status)

    except Exception as error:
        st.error(f"Could not resume the requested action: {error}")
        return

    remember("assistant", reply)

    # Redraw so the reply appears in normal chat order and the panel updates
    st.rerun()


def handle_user_input(disabled):
    """Draw the input box; handle attachments, then get and show a reply.

    With accept_file set, st.chat_input returns an object with .text and
    .files instead of a plain string. While an approval is pending the box is
    disabled, so the only way forward is the approve or reject button.
    """
    submission = st.chat_input(
        "Type here, or attach a PDF",
        accept_file="multiple",
        file_type=ACCEPTED_FILE_TYPES,
        disabled=disabled,
    )
    if not submission:
        return

    text = (submission.text or "").strip()
    files = submission.files or []

    # ---- Attachments first, so the document is searchable before the model runs
    if files:
        indexed, skipped, failed = index_new_files(files)

        if indexed:
            st.toast("Indexed: " + ", ".join(indexed), icon="✅")
        if skipped:
            st.toast("Already indexed: " + ", ".join(skipped), icon="ℹ️")
        for name, error in failed:
            st.error(f"Could not index {name}: {error}")

    # A file sent with no question just gets indexed; there is nothing to answer
    if not text:
        return

    # ---- The message itself
    shown = text
    if files:
        attached = " ".join(f"`📎 {file.name}`" for file in files)
        shown = f"{text}\n\n{attached}"

    remember("user", shown)
    with st.chat_message("user"):
        st.markdown(shown)

    thread_id = st.session_state["thread_id"]

    with st.chat_message("assistant"):
        status = ToolStatus()
        reply = st.write_stream(
            stream_graph(
                {"messages": [HumanMessage(content=text)]},
                thread_id,
                on_tool_start=status.started,
                on_tool_end=status.ended,
            )
        )
        paused = settle_after_stream(thread_id, status)

    remember("assistant", reply)

    # The approval panel is drawn above the input, so a rerun is what makes it
    # appear straight after the interrupt rather than on the next click
    if paused:
        st.rerun()


# =============================================================================
# 4. The app, in the order it runs on every rerun
# =============================================================================

def main():
    st.set_page_config(page_title="Agentic Chatbot", page_icon="🤖")
    st.title("Agentic Chatbot with LangGraph")

    init_session_state()

    # The checkpointer decides whether an approval is outstanding, so ask it
    # before anything is drawn
    sync_pending_interrupt(st.session_state["thread_id"])
    pending = pending_for_current_thread()

    render_sidebar()
    render_history()

    if pending:
        render_approval_panel(pending)

    handle_user_input(disabled=bool(pending))


main()