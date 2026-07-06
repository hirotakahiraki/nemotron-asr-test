const form = document.querySelector("#realtime-form");
const fileInput = document.querySelector("#file-input");
const fileName = document.querySelector("#file-name");
const videoPreview = document.querySelector("#video-preview");
const result = document.querySelector("#result");
const statusText = document.querySelector("#status");
const prepareButton = document.querySelector("#prepare-button");
const progress = document.querySelector("#progress");

let sessionId = null;
let tickTimer = null;
let inFlight = false;
let lastSentTime = 0;

fileInput.addEventListener("change", async () => {
  await closeSession();
  const file = fileInput.files[0];
  fileName.textContent = file ? file.name : "MP4 / MOV / WebM";
  if (videoPreview.src) {
    URL.revokeObjectURL(videoPreview.src);
  }
  if (file) {
    videoPreview.src = URL.createObjectURL(file);
    videoPreview.hidden = false;
    videoPreview.load();
    progress.textContent = "未準備";
    statusText.textContent = "待機中";
    result.textContent = "リアルタイム準備後、動画を再生してください。";
  } else {
    videoPreview.removeAttribute("src");
    videoPreview.hidden = true;
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = fileInput.files[0];
  if (!file) return;

  await closeSession();
  const body = new FormData();
  body.append("file", file);
  body.append("target_lang", document.querySelector("#target-lang").value);
  body.append("strip_lang_tags", document.querySelector("#strip-tags").checked ? "true" : "false");

  setPreparing(true, "準備中");
  result.textContent = "音声抽出と ASR セッション初期化を実行しています。初回はモデル読み込みに時間がかかります。";

  try {
    const response = await fetch("/api/realtime/session", { method: "POST", body });
    const payload = await readPayload(response);
    if (!response.ok) throw new Error(payload.detail || "リアルタイム準備に失敗しました。");
    sessionId = payload.session_id;
    lastSentTime = 0;
    progress.textContent = `0.00s / chunk ${payload.chunk_seconds}s`;
    statusText.textContent = "準備完了";
    result.textContent = "動画を再生すると、再生位置までの ASR 結果が更新されます。";
    startTicker();
  } catch (error) {
    statusText.textContent = "エラー";
    result.textContent = error instanceof Error ? error.message : String(error);
  } finally {
    setPreparing(false);
  }
});

videoPreview.addEventListener("play", () => {
  startTicker();
  tick();
});

videoPreview.addEventListener("pause", () => {
  tick();
});

videoPreview.addEventListener("seeked", () => {
  tick();
});

window.addEventListener("pagehide", () => {
  if (sessionId) {
    fetch(`/api/realtime/session/${sessionId}`, { method: "DELETE", keepalive: true }).catch(() => {});
  }
});

function startTicker() {
  if (tickTimer) return;
  tickTimer = window.setInterval(tick, 800);
}

async function tick() {
  if (!sessionId || inFlight) return;
  const currentTime = videoPreview.currentTime || 0;
  if (currentTime <= lastSentTime && !videoPreview.paused) return;
  lastSentTime = Math.max(lastSentTime, currentTime);

  inFlight = true;
  statusText.textContent = videoPreview.paused ? "同期中" : "再生中";
  try {
    const response = await fetch(`/api/realtime/session/${sessionId}/advance`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ current_time: currentTime }),
    });
    const payload = await readPayload(response);
    if (!response.ok) {
      if (response.status === 404) {
        sessionId = null;
        if (tickTimer) {
          window.clearInterval(tickTimer);
          tickTimer = null;
        }
        statusText.textContent = "再準備が必要";
        progress.textContent = "session expired";
        result.textContent = "サーバが再起動されたため ASR セッションが切れました。リアルタイム準備をもう一度実行してください。";
        return;
      }
      throw new Error(payload.detail || "ASR 更新に失敗しました。");
    }
    result.textContent = payload.text || "(まだ確定テキストはありません)";
    progress.textContent = `${payload.processed_seconds.toFixed(2)}s / video ${currentTime.toFixed(2)}s`;
    statusText.textContent = payload.done ? "完了" : videoPreview.paused ? "停止中" : "再生中";
  } catch (error) {
    statusText.textContent = "エラー";
    result.textContent = error instanceof Error ? error.message : String(error);
  } finally {
    inFlight = false;
  }
}

async function closeSession() {
  if (tickTimer) {
    window.clearInterval(tickTimer);
    tickTimer = null;
  }
  if (!sessionId) return;
  const oldSessionId = sessionId;
  sessionId = null;
  await fetch(`/api/realtime/session/${oldSessionId}`, { method: "DELETE" }).catch(() => {});
}

async function readPayload(response) {
  const text = await response.text();
  try {
    return JSON.parse(text);
  } catch {
    return { detail: text || "Request failed." };
  }
}

function setPreparing(isPreparing, label = "待機中") {
  prepareButton.disabled = isPreparing;
  prepareButton.textContent = isPreparing ? "準備中..." : "リアルタイム準備";
  if (isPreparing) {
    statusText.textContent = label;
  }
}
