/*
 * floating_chatbot.js
 * Reusable Floating, Draggable AI Chatbot Component (Mouse + Touch, Viewport Clamping)
 */

(function () {
  "use strict";

  const POS_STORAGE_KEY = "cg_chatbot_pos_v1";
  const OPEN_STORAGE_KEY = "cg_chatbot_open_v1";
  const VIEWPORT_PAD = 8;

  document.addEventListener("DOMContentLoaded", () => {
    const root = document.getElementById("cg-float-root");
    if (!root) return;

    const launcher = document.getElementById("cg-float-launcher");
    const win = document.getElementById("cg-float-window");
    const header = document.getElementById("cg-float-header");
    const messagesEl = document.getElementById("cg-float-messages");
    const inputEl = document.getElementById("cg-float-input");
    const sendBtn = document.getElementById("cg-float-send");
    const resetBtn = document.getElementById("cg-float-reset");
    const minimizeBtn = document.getElementById("cg-float-minimize");
    const expandBtn = document.getElementById("cg-float-expand");
    const closeBtn = document.getElementById("cg-float-close");
    const errorBox = document.getElementById("cg-float-error");
    const childSelect = document.getElementById("cg-float-child-select");

    let activeChildId = root.dataset.childId ? parseInt(root.dataset.childId, 10) : null;
    let isOpen = false;
    let isSending = false;
    let didDragLauncher = false;

    const cleanups = [];
    const on = (el, evt, fn, opts) => {
      if (!el) return;
      el.addEventListener(evt, fn, opts);
      cleanups.push(() => el.removeEventListener(evt, fn, opts));
    };

    function clampPos(left, top, el) {
      const rect = el.getBoundingClientRect();
      const w = rect.width || el.offsetWidth || 60;
      const h = rect.height || el.offsetHeight || 60;
      const maxL = Math.max(VIEWPORT_PAD, window.innerWidth - w - VIEWPORT_PAD);
      const maxT = Math.max(VIEWPORT_PAD, window.innerHeight - h - VIEWPORT_PAD);
      return {
        left: Math.min(Math.max(VIEWPORT_PAD, left), maxL),
        top: Math.min(Math.max(VIEWPORT_PAD, top), maxT),
      };
    }

    function savePos(left, top) {
      try {
        sessionStorage.setItem(POS_STORAGE_KEY, JSON.stringify({ left, top }));
      } catch (e) {
        // Ignore storage errors
      }
    }

    function loadPos() {
      try {
        const raw = sessionStorage.getItem(POS_STORAGE_KEY);
        return raw ? JSON.parse(raw) : null;
      } catch (e) {
        return null;
      }
    }

    function applyPosition(el, left, top) {
      const clamped = clampPos(left, top, el);
      el.style.left = `${clamped.left}px`;
      el.style.top = `${clamped.top}px`;
      el.style.right = "auto";
      el.style.bottom = "auto";
      return clamped;
    }

    function setInitialLauncherPos() {
      const saved = loadPos();
      if (saved && typeof saved.left === "number" && typeof saved.top === "number") {
        applyPosition(launcher, saved.left, saved.top);
      } else {
        const defLeft = window.innerWidth - 60 - 24;
        const defTop = window.innerHeight - 60 - 24;
        applyPosition(launcher, defLeft, defTop);
      }
    }

    function syncWindowToLauncherOrSaved() {
      const saved = loadPos();
      if (saved && typeof saved.left === "number" && typeof saved.top === "number") {
        // Anchor bottom-right near saved corner if near bottom/right, or use saved top-left clamped
        const w = win.offsetWidth || 380;
        const h = win.offsetHeight || 540;
        const targetLeft = saved.left > window.innerWidth / 2 ? saved.left + 60 - w : saved.left;
        const targetTop = saved.top > window.innerHeight / 2 ? saved.top + 60 - h : saved.top;
        applyPosition(win, targetLeft, targetTop);
      } else {
        const defLeft = window.innerWidth - (win.offsetWidth || 380) - 24;
        const defTop = window.innerHeight - (win.offsetHeight || 540) - 24;
        applyPosition(win, defLeft, defTop);
      }
    }

    function openChat() {
      isOpen = true;
      launcher.classList.add("cg-hidden");
      win.classList.remove("cg-hidden");
      win.classList.remove("cg-minimized");
      syncWindowToLauncherOrSaved();
      scrollToBottom();
      try { sessionStorage.setItem(OPEN_STORAGE_KEY, "1"); } catch (e) {}
      if (inputEl) setTimeout(() => inputEl.focus(), 80);
    }

    function closeChat() {
      isOpen = false;
      const wRect = win.getBoundingClientRect();
      win.classList.add("cg-hidden");
      launcher.classList.remove("cg-hidden");
      // Keep launcher near the window's current corner
      const lPos = applyPosition(launcher, wRect.right - 60, wRect.bottom - 60);
      savePos(lPos.left, lPos.top);
      try { sessionStorage.setItem(OPEN_STORAGE_KEY, "0"); } catch (e) {}
    }

    // ── Unified Pointer Drag (Mouse + Touch) ──
    function makeDraggable(handleEl, targetEl, options = {}) {
      let dragging = false;
      let startX = 0;
      let startY = 0;
      let origLeft = 0;
      let origTop = 0;
      let moved = false;

      const onPointerDown = (e) => {
        if (options.ignoreButtons && e.target.closest("button, select, input, textarea, a")) {
          return;
        }
        if (e.button !== undefined && e.button !== 0 && e.pointerType === "mouse") return;

        const rect = targetEl.getBoundingClientRect();
        dragging = true;
        moved = false;
        startX = e.clientX;
        startY = e.clientY;
        origLeft = rect.left;
        origTop = rect.top;

        if (targetEl === launcher) didDragLauncher = false;
        targetEl.classList.add("cg-dragging");
        if (handleEl.setPointerCapture && e.pointerId !== undefined) {
          try { handleEl.setPointerCapture(e.pointerId); } catch (err) {}
        }
      };

      const onPointerMove = (e) => {
        if (!dragging) return;
        const dx = e.clientX - startX;
        const dy = e.clientY - startY;
        if (!moved && (Math.abs(dx) > 5 || Math.abs(dy) > 5)) {
          moved = true;
          if (targetEl === launcher) didDragLauncher = true;
        }
        if (moved) {
          e.preventDefault();
          applyPosition(targetEl, origLeft + dx, origTop + dy);
        }
      };

      const onPointerUp = (e) => {
        if (!dragging) return;
        dragging = false;
        targetEl.classList.remove("cg-dragging");
        if (handleEl.releasePointerCapture && e.pointerId !== undefined) {
          try { handleEl.releasePointerCapture(e.pointerId); } catch (err) {}
        }
        if (moved) {
          const rect = targetEl.getBoundingClientRect();
          savePos(rect.left, rect.top);
        }
      };

      on(handleEl, "pointerdown", onPointerDown);
      on(window, "pointermove", onPointerMove);
      on(window, "pointerup", onPointerUp);
      on(window, "pointercancel", onPointerUp);
    }

    makeDraggable(launcher, launcher, { ignoreButtons: false });
    makeDraggable(header, win, { ignoreButtons: true });

    // Re-clamp on viewport resize
    on(window, "resize", () => {
      const activeEl = isOpen ? win : launcher;
      const r = activeEl.getBoundingClientRect();
      applyPosition(activeEl, r.left, r.top);
    });

    // Launcher click (ignored if user just dragged it)
    on(launcher, "click", () => {
      if (didDragLauncher) {
        didDragLauncher = false;
        return;
      }
      openChat();
    });

    on(closeBtn, "click", closeChat);

    on(minimizeBtn, "click", () => {
      win.classList.toggle("cg-minimized");
      const r = win.getBoundingClientRect();
      applyPosition(win, r.left, r.top);
    });

    on(expandBtn, "click", () => {
      win.classList.remove("cg-minimized");
      win.classList.toggle("cg-expanded");
      const icon = expandBtn.querySelector("i");
      if (icon) {
        icon.className = win.classList.contains("cg-expanded")
          ? "fas fa-compress-alt"
          : "fas fa-expand-alt";
      }
      setTimeout(() => {
        const r = win.getBoundingClientRect();
        applyPosition(win, r.left, r.top);
        scrollToBottom();
      }, 220);
    });

    if (childSelect) {
      on(childSelect, "change", () => {
        activeChildId = childSelect.value ? parseInt(childSelect.value, 10) : null;
      });
    }

    function scrollToBottom() {
      if (messagesEl) messagesEl.scrollTop = messagesEl.scrollHeight;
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

    function nowTime() {
      return new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
    }

    function appendMessage(role, text, timestamp) {
      if (!messagesEl) return;
      const row = document.createElement("div");
      row.className = `cg-fmsg ${role === "user" ? "cg-fmsg-user" : "cg-fmsg-bot"}`;

      const bubble = document.createElement("div");
      bubble.className = "cg-fmsg-bubble";
      bubble.textContent = text;

      const time = document.createElement("div");
      time.className = "cg-fmsg-time";
      time.textContent = timestamp || nowTime();

      row.appendChild(bubble);
      row.appendChild(time);
      messagesEl.appendChild(row);
      scrollToBottom();
    }

    function appendTyping() {
      const row = document.createElement("div");
      row.className = "cg-fmsg cg-fmsg-bot";
      const bubble = document.createElement("div");
      bubble.className = "cg-fmsg-bubble";
      bubble.innerHTML = '<div class="cg-typing-dots"><span></span><span></span><span></span></div>';
      row.appendChild(bubble);
      messagesEl.appendChild(row);
      scrollToBottom();
      return row;
    }

    async function sendMessage() {
      const query = (inputEl ? inputEl.value : "").trim();
      if (!query || isSending) return;

      showError("");
      isSending = true;
      if (sendBtn) sendBtn.disabled = true;

      appendMessage("user", query, nowTime());
      if (inputEl) inputEl.value = "";

      const typingRow = appendTyping();

      try {
        const resp = await fetch("/api/chatbot/message", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query, child_id: activeChildId }),
        });
        const data = await resp.json().catch(() => ({}));
        typingRow.remove();

        if (!resp.ok) {
          showError(data.error || "Unable to reach the assistant. Please try again.");
          return;
        }
        if (!data.reply) {
          showError("Received an empty response. Please try asking again.");
          return;
        }
        appendMessage("assistant", data.reply, data.timestamp || nowTime());
      } catch (err) {
        typingRow.remove();
        showError("Network error while contacting the assistant.");
      } finally {
        isSending = false;
        if (sendBtn) sendBtn.disabled = false;
        if (inputEl) inputEl.focus();
      }
    }

    on(sendBtn, "click", sendMessage);
    on(inputEl, "keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    });

    on(resetBtn, "click", async () => {
      showError("");
      try {
        await fetch("/api/chatbot/reset", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ child_id: activeChildId }),
        });
      } catch (e) {}
      if (messagesEl) {
        const welcome = messagesEl.querySelector('[data-welcome="true"]');
        messagesEl.innerHTML = "";
        if (welcome) messagesEl.appendChild(welcome);
      }
    });

    // Initialize position & restore open state across authenticated page navigation
    setInitialLauncherPos();
    try {
      if (sessionStorage.getItem(OPEN_STORAGE_KEY) === "1") {
        openChat();
      }
    } catch (e) {}

    on(window, "beforeunload", () => {
      cleanups.forEach((fn) => fn());
    });
  });
})();
