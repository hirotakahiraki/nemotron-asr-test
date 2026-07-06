const form = document.querySelector("#asr-form");
const fileInput = document.querySelector("#file-input");
const fileName = document.querySelector("#file-name");
const videoPreview = document.querySelector("#video-preview");
const result = document.querySelector("#result");
const statusText = document.querySelector("#status");
const submitButton = document.querySelector("#submit-button");

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  fileName.textContent = file ? file.name : "MP4 / MOV / WebM";
  if (videoPreview.src) {
    URL.revokeObjectURL(videoPreview.src);
  }
  if (file) {
    videoPreview.src = URL.createObjectURL(file);
    videoPreview.hidden = false;
    videoPreview.load();
  } else {
    videoPreview.removeAttribute("src");
    videoPreview.hidden = true;
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = fileInput.files[0];
  if (!file) return;

  const body = new FormData();
  body.append("file", file);
  body.append("target_lang", document.querySelector("#target-lang").value);
  body.append("strip_lang_tags", document.querySelector("#strip-tags").checked ? "true" : "false");

  setBusy(true, "推論中");
  result.textContent = "音声抽出とストリーミング ASR を実行しています。初回はモデル読み込みに時間がかかります。";

  try {
    const response = await fetch("/api/transcribe", {
      method: "POST",
      body,
    });
    const text = await response.text();
    let payload;
    try {
      payload = JSON.parse(text);
    } catch {
      payload = { detail: text || "推論に失敗しました。" };
    }
    if (!response.ok) {
      throw new Error(payload.detail || "推論に失敗しました。");
    }
    result.textContent = payload.text || "(空の結果)";
    statusText.textContent = `完了 / ${payload.chunk_seconds}s chunk`;
  } catch (error) {
    result.textContent = error instanceof Error ? error.message : String(error);
    statusText.textContent = "エラー";
  } finally {
    setBusy(false);
  }
});

function setBusy(isBusy, label = "待機中") {
  submitButton.disabled = isBusy;
  submitButton.textContent = isBusy ? "処理中..." : "推論を実行";
  if (isBusy) {
    statusText.textContent = label;
  }
}
