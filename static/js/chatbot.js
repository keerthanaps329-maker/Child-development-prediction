/*
 * chatbot.js
 * Frontend controller for ChildGrowth AI Chatbot Landing Page & Chat Workspace
 */

document.addEventListener("DOMContentLoaded", () => {
  const root = document.getElementById("cg-chatbot-root");
  if (!root) return;

  const landingEl = document.getElementById("chatbot-landing");
  const workspaceEl = document.getElementById("chatbot-workspace");
  const startBtn = document.getElementById("start-chat-btn");
  const backBtn = document.getElementById("back-to-landing-btn");
  const resetBtn = document.getElementById("reset-chat-btn");
  const messagesEl = document.getElementById("cg-chat-messages");
  const inputEl = document.getElementById("cg-chat-input");
  const sendBtn = document.getElementById("cg-send-btn");
  const errorBox = document.getElementById("cg-chat-error");
  const childSelect = document.getElementById("cg-child-select");

  let activeChildId = root.dataset.childId ? parseInt(root.dataset.childId, 10) : null;
  let isSending = false;

  if (childSelect) {
    childSelect.addEventListener("change", () => {
      const val = childSelect.value;
      if (val) {
        window.location.href = `/chatbot/${encodeURIComponent(val)}`;
      }
    });
  }

  function showWorkspace() {
    if (landingEl) landingEl.classList.add("d-none");
    if (workspaceEl) workspaceEl.classList.remove("d-none");
    scrollToBottom();
    if (inputEl) inputEl.focus();
  }

  function showLanding() {
    if (workspaceEl) workspaceEl.classList.add("d-none");
    if (landingEl) landingEl.classList.remove("d-none");
  }

  function scrollToBottom() {
    if (messagesEl) {
      messagesEl.scrollTop = messagesEl.scrollHeight;
    }
  }

  function showError(msg) {
    if (!errorBox) return;
    if (!msg) {
      errorBox.classList.add("d-none");
      errorBox.textContent = "";
      return;
    }
    errorBox.textContent = msg;
    errorBox.classList.remove("d-none");
  }

  function formatTimeNow() {
    return new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  }

  function appendMessage(role, text, timestamp, layerLabel) {
    if (!messagesEl) return;
    const row = document.createElement("div");
    row.className = `cg-msg-row ${role === "user" ? "cg-user" : "cg-assistant"}`;

    const bubble = document.createElement("div");
    bubble.className = "cg-bubble";
    bubble.textContent = text;

    const meta = document.createElement("div");
    meta.className = "cg-msg-meta";
    const timeSpan = document.createElement("span");
    timeSpan.textContent = timestamp || formatTimeNow();
    meta.appendChild(timeSpan);

    if (role === "assistant" && layerLabel) {
      const pill = document.createElement("span");
      pill.className = "cg-layer-pill";
      pill.textContent = layerLabel;
      meta.appendChild(pill);
    }

    row.appendChild(bubble);
    row.appendChild(meta);
    messagesEl.appendChild(row);
    scrollToBottom();
  }

  function appendTypingIndicator() {
    if (!messagesEl) return null;
    const row = document.createElement("div");
    row.className = "cg-msg-row cg-assistant";
    row.id = "cg-typing-row";

    const bubble = document.createElement("div");
    bubble.className = "cg-bubble";
    bubble.innerHTML = '<div class="cg-typing-dots"><span></span><span></span><span></span></div>';

    row.appendChild(bubble);
    messagesEl.appendChild(row);
    scrollToBottom();
    return row;
  }

  async function sendQuery(queryText) {
    const query = (queryText || "").trim();
    if (!query || isSending) return;

    showWorkspace();
    showError("");
    isSending = true;
    if (sendBtn) sendBtn.disabled = true;

    appendMessage("user", query, formatTimeNow());
    if (inputEl) inputEl.value = "";

    const typingRow = appendTypingIndicator();

    try {
      const resp = await fetch("/api/chatbot/message", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          child_id: activeChildId,
        }),
      });

      const data = await resp.json().catch(() => ({}));
      if (typingRow) typingRow.remove();

      if (!resp.ok) {
        showError(data.error || "Unable to get a response right now. Please try again.");
        return;
      }

      if (!data.reply) {
        showError("Received an empty response. Please try asking again.");
        return;
      }

      appendMessage("assistant", data.reply, data.timestamp || formatTimeNow(), data.layer || "");
    } catch (err) {
      if (typingRow) typingRow.remove();
      showError("Network error while contacting the assistant. Please check your connection.");
    } finally {
      isSending = false;
      if (sendBtn) sendBtn.disabled = false;
      if (inputEl) inputEl.focus();
    }
  }

  if (startBtn) {
    startBtn.addEventListener("click", showWorkspace);
  }
  if (backBtn) {
    backBtn.addEventListener("click", showLanding);
  }

  if (sendBtn) {
    sendBtn.addEventListener("click", () => {
      sendQuery(inputEl ? inputEl.value : "");
    });
  }

  if (inputEl) {
    inputEl.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendQuery(inputEl.value);
      }
    });
  }

  document.querySelectorAll("[data-chatbot-prompt]").forEach((el) => {
    el.addEventListener("click", () => {
      const prompt = el.getAttribute("data-chatbot-prompt");
      if (prompt) sendQuery(prompt);
    });
  });

  if (resetBtn) {
    resetBtn.addEventListener("click", async () => {
      showError("");
      try {
        await fetch("/api/chatbot/reset", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ child_id: activeChildId }),
        });
      } catch (e) {
        // Ignore network error on reset
      }
      if (messagesEl) {
        const welcomeNode = messagesEl.querySelector("[data-welcome-msg]");
        messagesEl.innerHTML = "";
        if (welcomeNode) messagesEl.appendChild(welcomeNode);
      }
    });
  }

  // If session already has chat history, open chat workspace directly
  if (root.dataset.hasHistory === "true") {
    showWorkspace();
  }
});
