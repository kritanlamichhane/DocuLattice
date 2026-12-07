const CLASS_COLORS = {
  "Title": "#8b5e34",
  "Section-header": "#9b7433",
  "Text": "#2d6a4f",
  "List-item": "#355070",
  "Table": "#6d597a",
  "Picture": "#1d4e89",
  "Caption": "#4a6fa5",
  "Formula": "#9e2a2b",
  "Footnote": "#6b655c",
  "Page-header": "#7f7970",
  "Page-footer": "#7f7970",
};

const ALLOWED_TABLE_TAGS = new Set(["TABLE", "THEAD", "TBODY", "TFOOT", "TR", "TH", "TD"]);

const state = {
  file: null,
  localImageUrl: null,
  schema: null,
  currentPageIdx: 0,
  selectedBlockId: null,
  hiddenLabels: new Set(),
  activeTab: "blocks",
};

const el = {
  healthBadge: document.getElementById("healthBadge"),
  parseForm: document.getElementById("parseForm"),
  dropZone: document.getElementById("dropZone"),
  fileInput: document.getElementById("fileInput"),
  fileLabel: document.getElementById("fileLabel"),
  apiKeyField: document.getElementById("apiKeyField"),
  apiKeyInput: document.getElementById("apiKeyInput"),
  pagesInput: document.getElementById("pagesInput"),
  parseBtn: document.getElementById("parseBtn"),
  errorBanner: document.getElementById("errorBanner"),
  workspace: document.getElementById("workspace"),
  prevPageBtn: document.getElementById("prevPageBtn"),
  nextPageBtn: document.getElementById("nextPageBtn"),
  pageCounter: document.getElementById("pageCounter"),
  overlayToggle: document.getElementById("overlayToggle"),
  legendBar: document.getElementById("legendBar"),
  pageImage: document.getElementById("pageImage"),
  overlayLayer: document.getElementById("overlayLayer"),
  summaryMeta: document.getElementById("summaryMeta"),
  blocksList: document.getElementById("blocksList"),
  markdownView: document.getElementById("markdownView"),
  jsonView: document.getElementById("jsonView"),
  copyBtn: document.getElementById("copyBtn"),
  downloadMdBtn: document.getElementById("downloadMdBtn"),
  downloadJsonBtn: document.getElementById("downloadJsonBtn"),
};

function colorFor(label) {
  return CLASS_COLORS[label] || "#22c55e";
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
      el.healthBadge.textContent = data.auth_required ? "Pipeline Ready (Protected)" : "Pipeline Ready";
      el.healthBadge.className = "status-pill status-healthy";
    } else {
      el.healthBadge.textContent = "Pipeline Degraded";
      el.healthBadge.className = "status-pill status-degraded";
    }
    if (el.apiKeyField) {
      el.apiKeyField.classList.toggle("hidden", !data.auth_required);
    }
  } catch {
    el.healthBadge.textContent = "API Unreachable";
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
    el.fileLabel.textContent = "Drop a PDF or document image here, or click to browse";
    el.parseBtn.disabled = true;
    return;
  }
  const sizeMb = (file.size / (1024 * 1024)).toFixed(2);
  el.fileLabel.textContent = `${file.name} (${sizeMb} MB)`;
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

function renderLegend(page) {
  const labels = Array.from(new Set(page.blocks.map((b) => b.label)));
  el.legendBar.innerHTML = "";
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

function renderCurrentPage() {
  if (!state.schema || !state.schema.pages.length) return;
  const pages = state.schema.pages;
  const page = pages[state.currentPageIdx];

  el.pageCounter.textContent = `Page ${page.page_num} (${state.currentPageIdx + 1}/${pages.length})`;
  el.prevPageBtn.disabled = state.currentPageIdx <= 0;
  el.nextPageBtn.disabled = state.currentPageIdx >= pages.length - 1;

  const previewSrc = page.preview_data_url || state.localImageUrl || "";
  el.pageImage.src = previewSrc;
  el.pageImage.style.display = previewSrc ? "block" : "none";

  renderLegend(page);

  el.overlayLayer.innerHTML = "";
  el.overlayLayer.style.display = el.overlayToggle.checked ? "block" : "none";

  el.blocksList.innerHTML = "";
  for (const block of page.blocks) {
    const hidden = state.hiddenLabels.has(block.label);
    const color = colorFor(block.label);
    const isSelected = state.selectedBlockId === block.block_id;

    if (!hidden && el.overlayToggle.checked) {
      const [nx1, ny1, nx2, ny2] = block.bbox_norm;
      const box = document.createElement("div");
      box.className = `bbox-box${isSelected ? " selected" : ""}`;
      box.style.left = `${nx1 * 100}%`;
      box.style.top = `${ny1 * 100}%`;
      box.style.width = `${Math.max(0.4, (nx2 - nx1) * 100)}%`;
      box.style.height = `${Math.max(0.4, (ny2 - ny1) * 100)}%`;
      box.style.borderColor = color;
      box.title = `#${block.block_id} ${block.label} (${(block.confidence * 100).toFixed(1)}%)`;

      const tag = document.createElement("span");
      tag.className = "bbox-tag";
      tag.style.background = color;
      tag.textContent = `#${block.block_id} ${block.label}`;
      box.appendChild(tag);

      box.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.selectedBlockId = block.block_id;
        renderCurrentPage();
        const card = el.blocksList.querySelector(`[data-block-id="${block.block_id}"]`);
        if (card) card.scrollIntoView({ behavior: "smooth", block: "nearest" });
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
    conf.className = "block-conf";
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
  el.summaryMeta.textContent = `${schema.source_filename} · ${schema.total_pages} page(s) · ${totalBlocks} blocks · ${totalTables} tables · ${elapsedMs} ms`;
  el.markdownView.textContent = schema.full_markdown || "(No Markdown extracted)";
  el.jsonView.textContent = JSON.stringify(schemaWithoutPreviews(schema), null, 2);

  el.workspace.classList.remove("hidden");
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
  const content =
    state.activeTab === "json" ? el.jsonView.textContent : state.schema.full_markdown;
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
  triggerDownload(
    `${stem}.json`,
    JSON.stringify(schemaWithoutPreviews(state.schema), null, 2),
    "application/json"
  );
});

checkHealth();
