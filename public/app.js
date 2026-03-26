const form = document.getElementById("analyzeForm");
const fruitInput = document.getElementById("fruitImage");
const leafInput = document.getElementById("leafImage");
const fruitPreview = document.getElementById("fruitPreview");
const leafPreview = document.getElementById("leafPreview");
const timelineList = document.getElementById("timeline");
const summaryBox = document.getElementById("summary");
const agentCards = document.getElementById("agentCards");
const analyzeBtn = document.getElementById("analyzeBtn");
const modePill = document.getElementById("modePill");

const standardModeBtn = document.getElementById("standardModeBtn");
const agenticModeBtn = document.getElementById("agenticModeBtn");
const themeToggleBtn = document.getElementById("themeToggleBtn");

const chatForm = document.getElementById("chatForm");
const chatInput = document.getElementById("chatInput");
const chatSendBtn = document.getElementById("chatSendBtn");
const chatMessages = document.getElementById("chatMessages");
const chatModePill = document.getElementById("chatModePill");

let analysisMode = "standard";
let currentTheme = "light";

function setPreview(input, target) {
  const file = input.files?.[0];
  if (!file) {
    target.style.display = "none";
    target.src = "";
    return;
  }

  const reader = new FileReader();
  reader.onload = () => {
    target.src = String(reader.result);
    target.style.display = "block";
  };
  reader.readAsDataURL(file);
}

function setAnalysisMode(mode) {
  analysisMode = mode === "agentic" ? "agentic" : "standard";
  standardModeBtn.classList.toggle("active", analysisMode === "standard");
  agenticModeBtn.classList.toggle("active", analysisMode === "agentic");
}

function toggleTheme() {
  currentTheme = currentTheme === "light" ? "dark" : "light";
  document.body.setAttribute("data-theme", currentTheme);
  themeToggleBtn.textContent = currentTheme === "dark" ? "Enable Light Theme" : "Enable Dark Theme";
}

function clearTimeline() {
  timelineList.innerHTML = "";
}

function pushTimeline(text, status = "running") {
  const li = document.createElement("li");
  li.textContent = text;
  li.className = status;
  timelineList.appendChild(li);
  timelineList.scrollTop = timelineList.scrollHeight;
  return li;
}

function extractErrorMessage(data, responseStatus) {
  if (!data || typeof data !== "object") {
    return `Request failed with status ${responseStatus}`;
  }

  const detail = data.detail;
  if (typeof detail === "string") {
    return detail;
  }
  if (Array.isArray(detail) && detail.length) {
    return detail.map((item) => item?.msg || item?.type || "validation issue").join(", ");
  }
  if (typeof data.details === "string") {
    return data.details;
  }
  if (typeof data.error === "string") {
    return data.error;
  }
  if (typeof data.message === "string") {
    return data.message;
  }
  return `Request failed with status ${responseStatus}`;
}

function setSummary(summary) {
  const safeActions = Array.isArray(summary.actions) ? summary.actions : [];
  const confidencePct = Math.round(Number(summary.confidence || 0) * 100);

  summaryBox.className = "summary";
  if (summary.eatable && summary.severity === "low") {
    summaryBox.classList.add("good");
  } else if (!summary.eatable || summary.severity === "high") {
    summaryBox.classList.add("bad");
  } else {
    summaryBox.classList.add("risky");
  }

  summaryBox.innerHTML = `
    <strong>Fruit:</strong> ${summary.fruitType || "Unknown"}<br />
    <strong>Disease:</strong> ${summary.finalDiseaseLabel || "Unknown"}<br />
    <strong>Confidence:</strong> ${confidencePct}%<br />
    <strong>Severity:</strong> ${summary.severity || "unknown"}<br />
    <strong>Eatable:</strong> ${summary.eatable ? "Likely yes" : "Not recommended"}<br /><br />
    <strong>Reasoning:</strong> ${summary.explanation || "No explanation provided."}<br /><br />
    <strong>Actions:</strong>
    <ul>${safeActions.map((item) => `<li>${item}</li>`).join("")}</ul>
  `;
}

function renderAgentCards(outputs) {
  agentCards.innerHTML = "";

  Object.entries(outputs || {}).forEach(([name, payload]) => {
    const card = document.createElement("article");
    card.className = "agent-card";

    const title = document.createElement("h3");
    title.textContent = name;

    const body = document.createElement("pre");
    body.textContent = JSON.stringify(payload, null, 2);

    card.appendChild(title);
    card.appendChild(body);
    agentCards.appendChild(card);
  });
}

function runVisualProcessingTrack() {
  const stagedMessages = [
    "Taking input image and metadata",
    "Verifying prompt safety and domain scope",
    analysisMode === "agentic" ? "Agentic orchestrator activated" : "Routing to IntakeAgent",
    "IntakeAgent identifying fruit type and quality",
    "FruitDiseaseAgent evaluating symptoms",
    "LeafReferenceAgent standby check",
    "EdibilityDecisionAgent preparing final judgement"
  ];

  let stepIndex = 0;
  const intervalId = setInterval(() => {
    if (stepIndex >= stagedMessages.length) {
      return;
    }

    const row = pushTimeline(stagedMessages[stepIndex], "running");
    setTimeout(() => {
      row.className = "done";
    }, 720);

    stepIndex += 1;
  }, 650);

  return () => clearInterval(intervalId);
}

function appendChatMessage(role, text) {
  const bubble = document.createElement("div");
  bubble.className = `chat-bubble ${role}`;
  bubble.textContent = text;
  chatMessages.appendChild(bubble);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

fruitInput.addEventListener("change", () => setPreview(fruitInput, fruitPreview));
leafInput.addEventListener("change", () => setPreview(leafInput, leafPreview));
standardModeBtn.addEventListener("click", () => setAnalysisMode("standard"));
agenticModeBtn.addEventListener("click", () => setAnalysisMode("agentic"));
themeToggleBtn.addEventListener("click", toggleTheme);

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  if (!fruitInput.files?.length) {
    pushTimeline("Please upload a fruit image first.", "error");
    return;
  }

  clearTimeline();
  agentCards.innerHTML = "";
  summaryBox.className = "summary empty";
  summaryBox.textContent = "Analyzing...";

  analyzeBtn.disabled = true;
  modePill.textContent = analysisMode === "agentic" ? "Agentic Processing" : "Processing";

  const stopVisualTrack = runVisualProcessingTrack();

  try {
    const payload = new FormData();
    payload.append("fruitImage", fruitInput.files[0]);
    payload.append("analysisMode", analysisMode);

    if (leafInput.files?.[0]) {
      payload.append("leafImage", leafInput.files[0]);
    }

    const response = await fetch("/api/analyze", {
      method: "POST",
      body: payload
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(extractErrorMessage(data, response.status));
    }

    stopVisualTrack();

    (data.timeline || []).forEach((line) => {
      pushTimeline(line, "done");
    });

    setSummary(data.summary || {});
    renderAgentCards(data.agentOutputs || {});

    modePill.textContent = data.mode === "demo"
      ? "Demo Mode"
      : analysisMode === "agentic"
        ? "Live Agentic"
        : "Live Standard";
  } catch (error) {
    stopVisualTrack();
    pushTimeline(`Analysis failed: ${error.message}`, "error");
    summaryBox.className = "summary bad";
    summaryBox.textContent = `Could not complete analysis: ${error.message}`;
    modePill.textContent = "Error";
  } finally {
    analyzeBtn.disabled = false;
  }
});

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();

  const question = chatInput.value.trim();
  if (!question) {
    return;
  }

  appendChatMessage("user", question);
  chatInput.value = "";
  chatSendBtn.disabled = true;
  chatModePill.textContent = analysisMode === "agentic" ? "Agentic Chat" : "Standard Chat";

  try {
    const payload = new FormData();
    payload.append("message", question);
    payload.append("analysisMode", analysisMode);

    const response = await fetch("/api/chat", {
      method: "POST",
      body: payload
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(extractErrorMessage(data, response.status));
    }

    appendChatMessage("agent", data.reply || "No reply from agent.");
    const timelineText = (data.timeline || []).join(" -> ");
    appendChatMessage("agent", `Process: ${timelineText}`);
  } catch (error) {
    appendChatMessage("agent", `Chat failed: ${error.message}`);
    chatModePill.textContent = "Chat Error";
  } finally {
    chatSendBtn.disabled = false;
  }
});
