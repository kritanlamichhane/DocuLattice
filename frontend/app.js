const CLASS_COLORS = {
  "Title": "#2563eb",
  "Section-header": "#0284c7",
  "Text": "#16a34a",
  "List-item": "#4f46e5",
  "Table": "#9333ea",
  "Picture": "#0d9488",
  "Caption": "#0891b2",
  "Formula": "#dc2626",
  "Footnote": "#71717a",
  "Page-header": "#52525b",
  "Page-footer": "#52525b",
};

const ALLOWED_TABLE_TAGS = new Set(["TABLE", "THEAD", "TBODY", "TFOOT", "TR", "TH", "TD"]);

const state = {
  file: null,
  localImageUrl: null,
  schema: null,
  rawJsonText: "",
  currentPageIdx: 0,
  selectedBlockId: null,
  hiddenLabels: new Set(),
  activeTab: "blocks",
  zoomMode: "fit", // "fit" | "manual"
  zoomFactor: 1.0,
};

const el = {
  healthBadge: document.getElementById("healthBadge"),
  parseForm: document.getElementById("parseForm"),
  dropZone: document.getElementById("dropZone"),
  fileInput: document.getElementById("fileInput"),
  fileLabel: document.getElementById("fileLabel"),
  fileActionBtn: document.getElementById("fileActionBtn"),
  apiKeyField: document.getElementById("apiKeyField"),
  apiKeyInput: document.getElementById("apiKeyInput"),
  pagesInput: document.getElementById("pagesInput"),
  parseBtn: document.getElementById("parseBtn"),
  errorBanner: document.getElementById("errorBanner"),
  prevPageBtn: document.getElementById("prevPageBtn"),
  nextPageBtn: document.getElementById("nextPageBtn"),
  pageCounter: document.getElementById("pageCounter"),
  zoomOutBtn: document.getElementById("zoomOutBtn"),
  zoomResetBtn: document.getElementById("zoomResetBtn"),
  zoomInBtn: document.getElementById("zoomInBtn"),
  zoomFitBtn: document.getElementById("zoomFitBtn"),
  overlayToggle: document.getElementById("overlayToggle"),
  legendBar: document.getElementById("legendBar"),
  canvasScroll: document.getElementById("canvasScroll"),
  emptyViewer: document.getElementById("emptyViewer"),
  pageStage: document.getElementById("pageStage"),
  pageImage: document.getElementById("pageImage"),
  overlayLayer: document.getElementById("overlayLayer"),
  summaryMeta: document.getElementById("summaryMeta"),
  emptyOutput: document.getElementById("emptyOutput"),
  blocksList: document.getElementById("blocksList"),
  markdownView: document.getElementById("markdownView"),
  jsonView: document.getElementById("jsonView"),
  copyBtn: document.getElementById("copyBtn"),
  downloadMdBtn: document.getElementById("downloadMdBtn"),
  downloadJsonBtn: document.getElementById("downloadJsonBtn"),
};

function colorFor(label) {
  return CLASS_COLORS[label] || "#2563eb";
}

function hexToRgba(hex, alpha) {
  const clean = hex.replace("#", "");
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function showError(message) {
  if (!message) {
    el.errorBanner.classList.add("hidden");
    el.errorBanner.textContent = "";
    return;
  }
  el.errorBanner.textContent = message;
  el.errorBanner.classList.remove("hidden");
}

async function checkHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    if (res.ok && data.pipeline_loaded) {
      el.healthBadge.textContent = data.auth_required ? "Ready · Auth" : "Ready";
      el.healthBadge.className = "status-pill status-healthy";
    } else {
      el.healthBadge.textContent = "Degraded";
      el.healthBadge.className = "status-pill status-degraded";
    }
    if (el.apiKeyField) {
      el.apiKeyField.classList.toggle("hidden", !data.auth_required);
    }
  } catch {
    el.healthBadge.textContent = "Offline";
    el.healthBadge.className = "status-pill status-degraded";
  }
}

function setSelectedFile(file) {
  if (state.localImageUrl) {
    URL.revokeObjectURL(state.localImageUrl);
    state.localImageUrl = null;
  }
  state.file = file || null;
  if (!file) {
    el.fileLabel.textContent = "Select PDF or image...";
    el.fileActionBtn.textContent = "Browse";
    el.parseBtn.disabled = true;
    return;
  }
  const sizeLabel =
    file.size >= 1024 * 1024
      ? `${(file.size / (1024 * 1024)).toFixed(2)} MB`
      : `${Math.max(1, Math.round(file.size / 1024))} KB`;
  el.fileLabel.textContent = `${file.name} (${sizeLabel})`;
  el.fileActionBtn.textContent = "Replace";
  el.parseBtn.disabled = false;
  if (file.type.startsWith("image/")) {
    state.localImageUrl = URL.createObjectURL(file);
  }
  showError("");
}

function buildSanitizedTableElement(rawHtml) {
  const parser = new DOMParser();
  const doc = parser.parseFromString(rawHtml || "<table></table>", "text/html");
  const srcTable = doc.querySelector("table");
  if (!srcTable) return null;

  function cloneClean(node) {
    if (node.nodeType === Node.TEXT_NODE) {
      return document.createTextNode(node.textContent || "");
    }
    if (node.nodeType !== Node.ELEMENT_NODE) {
      return null;
    }
    const tag = node.tagName.toUpperCase();
    if (!ALLOWED_TABLE_TAGS.has(tag)) {
      return document.createTextNode(node.textContent || "");
    }
    const cleanEl = document.createElement(tag.toLowerCase());
    if (tag === "TD" || tag === "TH") {
      const rSpan = node.getAttribute("rowspan");
      const cSpan = node.getAttribute("colspan");
      if (rSpan && /^\d+$/.test(rSpan)) cleanEl.setAttribute("rowspan", rSpan);
      if (cSpan && /^\d+$/.test(cSpan)) cleanEl.setAttribute("colspan", cSpan);
    }
    for (const child of node.childNodes) {
      const cleanChild = cloneClean(child);
      if (cleanChild) cleanEl.appendChild(cleanChild);
    }
    return cleanEl;
  }

  return cloneClean(srcTable);
}

function schemaWithoutPreviews(schema) {
  return {
    ...schema,
    pages: schema.pages.map((p) => {
      const { preview_data_url, ...rest } = p;
      return rest;
    }),
  };
}

function renderHighlightedJson(jsonString) {
  el.jsonView.innerHTML = "";
  const lines = jsonString.split("\n");
  const frag = document.createDocumentFragment();
  const tokenRegex =
    /("(?:\\u[a-fA-F0-9]{4}|\\[^u]|[^\\"])*"\s*:)|("(?:\\u[a-fA-F0-9]{4}|\\[^u]|[^\\"])*")|\b(true|false|null)\b|(-?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)|([{}[\],:])/g;

  lines.forEach((line, idx) => {
    const row = document.createElement("div");
    row.className = "json-line";

    const ln = document.createElement("span");
    ln.className = "json-ln";
    ln.textContent = String(idx + 1);

    const code = document.createElement("span");
    code.className = "json-code";

    let lastIndex = 0;
    let match;
    tokenRegex.lastIndex = 0;
    while ((match = tokenRegex.exec(line)) !== null) {
      if (match.index > lastIndex) {
        code.appendChild(document.createTextNode(line.slice(lastIndex, match.index)));
      }
      const span = document.createElement("span");
      if (match[1]) {
        span.className = "tok-key";
      } else if (match[2]) {
        span.className = "tok-str";
      } else if (match[3]) {
        span.className = "tok-bool";
      } else if (match[4]) {
        span.className = "tok-num";
      } else {
        span.className = "tok-punct";
      }
      span.textContent = match[0];
      code.appendChild(span);
      lastIndex = tokenRegex.lastIndex;
    }
    if (lastIndex < line.length) {
      code.appendChild(document.createTextNode(line.slice(lastIndex)));
    }

    row.appendChild(ln);
    row.appendChild(code);
    frag.appendChild(row);
  });

  el.jsonView.appendChild(frag);
}

function applyZoom() {
  if (!el.pageImage.naturalWidth) return;
  if (state.zoomMode === "fit") {
    const available = Math.max(240, el.canvasScroll.clientWidth - 42);
    const targetWidth = Math.min(el.pageImage.naturalWidth, available);
    el.pageImage.style.width = `${targetWidth}px`;
    el.zoomResetBtn.textContent = `${Math.round((targetWidth / el.pageImage.naturalWidth) * 100)}%`;
    el.zoomFitBtn.classList.add("active");
  } else {
    el.pageImage.style.width = `${Math.round(el.pageImage.naturalWidth * state.zoomFactor)}px`;
    el.zoomResetBtn.textContent = `${Math.round(state.zoomFactor * 100)}%`;
    el.zoomFitBtn.classList.remove("active");
  }
}

function renderLegend(page) {
  const labels = Array.from(new Set(page.blocks.map((b) => b.label)));
  el.legendBar.innerHTML = "";
  el.legendBar.classList.toggle("hidden", labels.length === 0);

  for (const label of labels) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = `legend-chip${state.hiddenLabels.has(label) ? " muted" : ""}`;
    const dot = document.createElement("span");
    dot.className = "legend-dot";
    dot.style.background = colorFor(label);
    chip.appendChild(dot);
    chip.appendChild(document.createTextNode(label));
    chip.addEventListener("click", () => {
      if (state.hiddenLabels.has(label)) {
        state.hiddenLabels.delete(label);
      } else {
        state.hiddenLabels.add(label);
      }
      renderCurrentPage();
    });
    el.legendBar.appendChild(chip);
  }
}

function selectAndScrollBlock(blockId) {
  state.selectedBlockId = blockId;
  renderCurrentPage();
  const card = el.blocksList.querySelector(`[data-block-id="${blockId}"]`);
  if (card) card.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function renderCurrentPage() {
  if (!state.schema || !state.schema.pages.length) return;
  const pages = state.schema.pages;
  const page = pages[state.currentPageIdx];

  el.pageCounter.textContent = `Page ${page.page_num} / ${pages.length}`;
  el.prevPageBtn.disabled = state.currentPageIdx <= 0;
  el.nextPageBtn.disabled = state.currentPageIdx >= pages.length - 1;

  const previewSrc = page.preview_data_url || state.localImageUrl || "";
  el.emptyViewer.classList.add("hidden");
  el.pageStage.classList.toggle("hidden", !previewSrc);
  if (previewSrc && el.pageImage.src !== previewSrc) {
    el.pageImage.onload = applyZoom;
    el.pageImage.src = previewSrc;
  } else if (previewSrc) {
    applyZoom();
  }

  renderLegend(page);

  el.overlayLayer.innerHTML = "";
  el.overlayLayer.style.display = el.overlayToggle.checked ? "block" : "none";

  el.emptyOutput.classList.add("hidden");
  el.blocksList.innerHTML = "";

  for (const block of page.blocks) {
    const hidden = state.hiddenLabels.has(block.label);
    const color = colorFor(block.label);
    const isSelected = state.selectedBlockId === block.block_id;

    if (!hidden && el.overlayToggle.checked) {
      const [nx1, ny1, nx2, ny2] = block.bbox_norm;
      const box = document.createElement("div");
      box.className = `bbox-box${isSelected ? " selected" : ""}`;
      box.dataset.blockId = String(block.block_id);
      box.style.left = `${nx1 * 100}%`;
      box.style.top = `${ny1 * 100}%`;
      box.style.width = `${Math.max(0.4, (nx2 - nx1) * 100)}%`;
      box.style.height = `${Math.max(0.4, (ny2 - ny1) * 100)}%`;
      box.style.borderColor = color;
      box.style.backgroundColor = hexToRgba(color, isSelected ? 0.22 : 0.12);
      box.title = `#${block.block_id} ${block.label} (${(block.confidence * 100).toFixed(1)}%)`;

      const tag = document.createElement("span");
      tag.className = "bbox-tag";
      tag.style.background = color;
      tag.textContent = `#${block.block_id} ${block.label}`;
      box.appendChild(tag);

      box.addEventListener("mouseenter", () => {
        box.style.backgroundColor = hexToRgba(color, 0.24);
        const card = el.blocksList.querySelector(`[data-block-id="${block.block_id}"]`);
        if (card) card.classList.add("selected");
      });
      box.addEventListener("mouseleave", () => {
        box.style.backgroundColor = hexToRgba(color, isSelected ? 0.22 : 0.12);
        if (!isSelected) {
          const card = el.blocksList.querySelector(`[data-block-id="${block.block_id}"]`);
          if (card) card.classList.remove("selected");
        }
      });
      box.addEventListener("click", (ev) => {
        ev.stopPropagation();
        selectAndScrollBlock(block.block_id);
      });

      el.overlayLayer.appendChild(box);
    }

    const card = document.createElement("article");
    card.className = `block-card${isSelected ? " selected" : ""}`;
    card.dataset.blockId = String(block.block_id);
    card.addEventListener("click", () => {
      state.selectedBlockId = block.block_id;
      renderCurrentPage();
    });

    const head = document.createElement("div");
    head.className = "block-card-head";

    const badge = document.createElement("span");
    badge.className = "block-badge";
    badge.style.background = color;
    badge.textContent = `#${block.block_id} ${block.label}`;

    const conf = document.createElement("span");
    conf.className = "mono-meta";
    conf.textContent = `${(block.confidence * 100).toFixed(1)}%`;

    head.appendChild(badge);
    head.appendChild(conf);
    card.appendChild(head);

    if (block.table && block.table.html) {
      const wrap = document.createElement("div");
      wrap.className = "table-wrap";
      const tableNode = buildSanitizedTableElement(block.table.html);
      if (tableNode) wrap.appendChild(tableNode);
      card.appendChild(wrap);
    } else if (block.text) {
      const p = document.createElement("p");
      p.className = "block-text";
      p.textContent = block.text;
      card.appendChild(p);
    } else if (block.markdown) {
      const p = document.createElement("p");
      p.className = "block-text";
      p.textContent = block.markdown;
      card.appendChild(p);
    }

    el.blocksList.appendChild(card);
  }
}

function renderDocument(schema, elapsedMs) {
  state.schema = schema;
  state.currentPageIdx = 0;
  state.selectedBlockId = null;

  const totalBlocks = schema.pages.reduce((acc, p) => acc + p.blocks.length, 0);
  const totalTables = schema.pages.reduce(
    (acc, p) => acc + p.blocks.filter((b) => b.label === "Table").length,
    0
  );
  el.summaryMeta.textContent = `${totalBlocks} blocks · ${totalTables} tables · ${elapsedMs} ms`;
  el.markdownView.textContent = schema.full_markdown || "(No Markdown extracted)";

  state.rawJsonText = JSON.stringify(schemaWithoutPreviews(schema), null, 2);
  renderHighlightedJson(state.rawJsonText);

  el.copyBtn.disabled = false;
  el.downloadMdBtn.disabled = false;
  el.downloadJsonBtn.disabled = false;

  renderCurrentPage();
}

function triggerDownload(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

el.fileInput.addEventListener("change", (ev) => {
  setSelectedFile(ev.target.files[0]);
});

el.dropZone.addEventListener("dragover", (ev) => {
  ev.preventDefault();
  el.dropZone.classList.add("drag-over");
});

el.dropZone.addEventListener("dragleave", () => {
  el.dropZone.classList.remove("drag-over");
});

el.dropZone.addEventListener("drop", (ev) => {
  ev.preventDefault();
  el.dropZone.classList.remove("drag-over");
  if (ev.dataTransfer.files && ev.dataTransfer.files.length) {
    setSelectedFile(ev.dataTransfer.files[0]);
  }
});

el.parseForm.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  if (!state.file) return;

  showError("");
  el.parseBtn.disabled = true;
  el.parseBtn.textContent = "Parsing...";

  const params = new URLSearchParams({ include_previews: "true" });
  const pagesVal = el.pagesInput.value.trim();
  if (pagesVal) params.set("pages", pagesVal);

  const formData = new FormData();
  formData.append("file", state.file);

  const headers = {};
  const apiKeyVal = el.apiKeyInput ? el.apiKeyInput.value.trim() : "";
  if (apiKeyVal) headers["X-API-Key"] = apiKeyVal;

  const started = performance.now();
  try {
    const res = await fetch(`/api/v1/parse?${params.toString()}`, {
      method: "POST",
      headers,
      body: formData,
    });
    const payload = await res.json();
    if (!res.ok) {
      throw new Error(payload.detail || `Request failed (${res.status})`);
    }
    const elapsedMs = Math.round(performance.now() - started);
    renderDocument(payload, elapsedMs);
  } catch (err) {
    showError(err.message || "Failed to parse document.");
  } finally {
    el.parseBtn.disabled = false;
    el.parseBtn.textContent = "Parse Document";
  }
});

el.prevPageBtn.addEventListener("click", () => {
  if (state.currentPageIdx > 0) {
    state.currentPageIdx -= 1;
    state.selectedBlockId = null;
    renderCurrentPage();
  }
});

el.nextPageBtn.addEventListener("click", () => {
  if (state.schema && state.currentPageIdx < state.schema.pages.length - 1) {
    state.currentPageIdx += 1;
    state.selectedBlockId = null;
    renderCurrentPage();
  }
});

el.zoomOutBtn.addEventListener("click", () => {
  if (!el.pageImage.naturalWidth) return;
  const current =
    state.zoomMode === "fit"
      ? parseFloat(el.pageImage.style.width || el.pageImage.clientWidth) / el.pageImage.naturalWidth
      : state.zoomFactor;
  state.zoomMode = "manual";
  state.zoomFactor = Math.max(0.4, Math.round((current - 0.15) * 100) / 100);
  applyZoom();
});

el.zoomInBtn.addEventListener("click", () => {
  if (!el.pageImage.naturalWidth) return;
  const current =
    state.zoomMode === "fit"
      ? parseFloat(el.pageImage.style.width || el.pageImage.clientWidth) / el.pageImage.naturalWidth
      : state.zoomFactor;
  state.zoomMode = "manual";
  state.zoomFactor = Math.min(2.5, Math.round((current + 0.15) * 100) / 100);
  applyZoom();
});

el.zoomResetBtn.addEventListener("click", () => {
  state.zoomMode = "manual";
  state.zoomFactor = 1.0;
  applyZoom();
});

el.zoomFitBtn.addEventListener("click", () => {
  state.zoomMode = "fit";
  applyZoom();
});

window.addEventListener("resize", () => {
  if (state.zoomMode === "fit") applyZoom();
});

el.overlayToggle.addEventListener("change", renderCurrentPage);

document.querySelectorAll(".tab").forEach((tabBtn) => {
  tabBtn.addEventListener("click", () => {
    state.activeTab = tabBtn.dataset.tab;
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    tabBtn.classList.add("active");
    document.getElementById(`tab-${state.activeTab}`).classList.add("active");
  });
});

el.copyBtn.addEventListener("click", async () => {
  if (!state.schema) return;
  const content = state.activeTab === "json" ? state.rawJsonText : state.schema.full_markdown;
  await navigator.clipboard.writeText(content);
  const prev = el.copyBtn.textContent;
  el.copyBtn.textContent = "Copied";
  setTimeout(() => {
    el.copyBtn.textContent = prev;
  }, 1200);
});

el.downloadMdBtn.addEventListener("click", () => {
  if (!state.schema) return;
  const stem = state.schema.source_filename.replace(/\.[^.]+$/, "");
  triggerDownload(`${stem}.md`, state.schema.full_markdown || "", "text/markdown");
});

el.downloadJsonBtn.addEventListener("click", () => {
  if (!state.schema) return;
  const stem = state.schema.source_filename.replace(/\.[^.]+$/, "");
  triggerDownload(`${stem}.json`, state.rawJsonText, "application/json");
});

checkHealth();
