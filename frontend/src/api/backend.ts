export async function analyzeAudio(file: File) {
  const formData = new FormData();
  formData.append("file", file);

  // 5-minute timeout — the pipeline involves whisper transcription + feature
  // extraction + 3 LLM agent calls + RAG report generation which can take
  // several minutes for longer recordings
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 5 * 60 * 1000);

  try {
    const res = await fetch("http://127.0.0.1:8000/analyze", {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });

    clearTimeout(timeoutId);

    if (!res.ok) {
      // Try to extract the detailed error message returned by FastAPI
      let detail = `Analysis failed (HTTP ${res.status}: ${res.statusText})`;
      try {
        const errorBody = await res.json();
        if (errorBody?.detail) {
          detail = typeof errorBody.detail === "string"
            ? errorBody.detail
            : JSON.stringify(errorBody.detail);
        }
      } catch {
        // Body wasn't valid JSON — use the default message
      }
      throw new Error(detail);
    }
    return res.json();
  } catch (err) {
    clearTimeout(timeoutId);
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new Error(
        "Analysis timed out. The server is taking too long to respond. " +
        "Please try recording a shorter audio clip (30-45 seconds)."
      );
    }
    throw err;
  }
}
