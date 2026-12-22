const $ = id => document.getElementById(id);
const make = (tag, text, cls) => {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  return el;
};
function status(id, message, type = "") {
  const el = $(id); el.textContent = message; el.className = "status " + type;
}
async function api(path, options) {
  const res = await fetch(path, options);
  const data = await res.json();
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail || data));
  return data;
}
const json = data => ({method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)});
async function refreshDocuments() {
  try {
    const data = await api("/api/documents");
    $("chunks").textContent = data.total_chunks;
    const selected = $("scope").value;
    $("scope").replaceChildren(new Option("All indexed documents", ""));
    $("documents").replaceChildren();
    if (!data.documents.length) $("documents").append(make("p", "No PDFs uploaded yet.", "muted"));
    for (const doc of data.documents) {
      const item = make("div", undefined, "doc");
      item.append(make("strong", doc.filename), make("small", (doc.size/1024).toFixed(1) + " KB · " + (doc.chunks ? doc.chunks + " indexed chunks" : "Not indexed")));
      if (doc.chunks) {
        $("scope").add(new Option(doc.filename, doc.key));
      } else {
        const retry = make("button", "Retry indexing", "secondary");
        retry.type = "button";
        retry.onclick = async () => {
          retry.disabled = true; status("upload-status", "Indexing document…");
          try {
            const res = await api("/api/index", json({key:doc.key}));
            status("upload-status", "Indexed " + res.chunks + " chunks.", "ok");
          } catch(e) { status("upload-status", e.message, "error"); }
          finally { await refreshDocuments(); retry.disabled = false; }
        };
        item.append(retry);
      }
      $("documents").append(item);
    }
    if ([...$("scope").options].some(x => x.value === selected)) $("scope").value = selected;
    $("system").textContent = "Storage & index connected";
  } catch(e) {
    $("system").textContent = "Dependency unavailable";
    $("documents").replaceChildren(make("p", e.message, "status error"));
  }
}
$("pdf").addEventListener("change", () => {
  $("file-label").textContent = $("pdf").files[0]?.name || "Choose a PDF";
});
$("upload-form").addEventListener("submit", async e => {
  e.preventDefault();
  const file = $("pdf").files[0];
  if (!file) return;
  const form = new FormData(); form.append("file", file);
  $("upload-btn").disabled = true;
  status("upload-status", "Uploading to AIStor and generating embeddings. This can take several minutes…");
  try {
    const data = await api("/api/upload", {method:"POST",body:form});
    status("upload-status", data.filename + " saved and indexed (" + data.chunks + " chunks).", "ok");
    $("upload-form").reset(); $("file-label").textContent = "Choose a PDF";
  } catch(e) { status("upload-status", e.message, "error"); }
  finally { await refreshDocuments(); $("upload-btn").disabled = false; }
});
$("ask-form").addEventListener("submit", async e => {
  e.preventDefault(); const question = $("question").value.trim();
  if (!question) return;
  $("ask-btn").disabled = true; $("result").hidden = true;
  status("ask-status", "Searching ChromaDB and generating an answer…");
  try {
    const data = await api("/api/ask",json({question,top_k:Number($("top-k").value),document_key:$("scope").value || null}));
    $("answer").textContent = data.answer;
    $("sources").replaceChildren();
    data.sources.forEach((s,i) => {
      const card = make("details",undefined,"source");
      card.append(make("summary","["+ (i+1) +"] "+s.filename+" · Page "+s.page+" · Distance "+s.distance),make("p",s.text));
      $("sources").append(card);
    });
    $("result").hidden = false; status("ask-status", "");
  } catch(e) { status("ask-status", e.message, "error"); }
  finally { $("ask-btn").disabled = false; }
});
$("refresh").onclick = refreshDocuments;
(async () => {
  try {
    const c = await api("/api/config");
    $("bucket").textContent = c.bucket; $("embedding").textContent = c.embedding_model;
    $("llm").textContent = c.llm_model; $("limit").textContent = "PDF only · Up to " + c.max_pdf_mb + " MB";
  } catch(e) { status("upload-status", e.message, "error"); }
  await refreshDocuments();
})();
