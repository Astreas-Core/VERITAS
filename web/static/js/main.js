document.addEventListener("DOMContentLoaded", () => {

    // ==========================================
    // 0. DARK / LIGHT THEME TOGGLE
    // ==========================================
    const themeToggle = document.getElementById("theme-toggle");
    const themeIcon = document.getElementById("theme-icon");
    const themeLabel = document.getElementById("theme-label");

    function applyTheme(theme) {
        document.documentElement.setAttribute("data-theme", theme);
        localStorage.setItem("veritas_theme", theme);
        if (themeIcon && themeLabel) {
            themeIcon.textContent = theme === "dark" ? "☀" : "☾";
            themeLabel.textContent = theme === "dark" ? "Light" : "Dark";
        }
    }

    const savedTheme = localStorage.getItem("veritas_theme") || "dark";
    applyTheme(savedTheme);

    if (themeToggle) {
        themeToggle.addEventListener("click", () => {
            const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
            applyTheme(next);
        });
    }

    // ==========================================
    // 1. INTERACTIVE FLUID NEURAL CONSTELLATION
    // ==========================================
    const canvas = document.getElementById("neural-canvas");
    if (canvas) {
        const ctx = canvas.getContext("2d");
        let w = (canvas.width = window.innerWidth);
        let h = (canvas.height = window.innerHeight);
        const mouse = { x: w / 2, y: h / 2, active: false };

        window.addEventListener("resize", () => {
            w = canvas.width = window.innerWidth;
            h = canvas.height = window.innerHeight;
        });

        window.addEventListener("pointermove", (e) => {
            mouse.x = e.clientX;
            mouse.y = e.clientY;
            mouse.active = true;
        }, { passive: true });

        const nodes = Array.from({ length: 58 }, () => ({
            x: Math.random() * w,
            y: Math.random() * h,
            vx: (Math.random() - 0.5) * 0.55,
            vy: (Math.random() - 0.5) * 0.55,
            r: Math.random() * 1.8 + 1.1,
        }));

        function tick() {
            ctx.clearRect(0, 0, w, h);
            for (let i = 0; i < nodes.length; i++) {
                const a = nodes[i];
                if (mouse.active) {
                    const dx = mouse.x - a.x;
                    const dy = mouse.y - a.y;
                    const dist = Math.hypot(dx, dy);
                    if (dist < 180 && dist > 1) {
                        a.vx += (dx / dist) * 0.018;
                        a.vy += (dy / dist) * 0.018;
                    }
                }
                a.vx *= 0.99;
                a.vy *= 0.99;
                a.x += a.vx;
                a.y += a.vy;
                if (a.x < 0 || a.x > w) a.vx *= -1;
                if (a.y < 0 || a.y > h) a.vy *= -1;

                ctx.beginPath();
                ctx.arc(a.x, a.y, a.r, 0, Math.PI * 2);
                const isDark = document.documentElement.getAttribute("data-theme") === "dark";
                ctx.fillStyle = isDark ? "rgba(56, 189, 248, 0.5)" : "rgba(255, 69, 0, 0.45)";
                ctx.fill();

                for (let j = i + 1; j < nodes.length; j++) {
                    const b = nodes[j];
                    const d = Math.hypot(a.x - b.x, a.y - b.y);
                    if (d < 135) {
                        ctx.beginPath();
                        ctx.moveTo(a.x, a.y);
                        ctx.lineTo(b.x, b.y);
                        ctx.strokeStyle = isDark
                            ? `rgba(248, 250, 252, ${(1 - d / 135) * 0.12})`
                            : `rgba(20, 20, 19, ${(1 - d / 135) * 0.14})`;
                        ctx.lineWidth = 1;
                        ctx.stroke();
                    }
                }
            }
            requestAnimationFrame(tick);
        }
        tick();
    }

    // ==========================================
    // 2. MORPHING VIEW SWITCHER
    // ==========================================
    const switchBtns = document.querySelectorAll(".switch-btn");
    const switcherPill = document.getElementById("switcher-pill");
    const viewPanels = document.querySelectorAll(".view-panel");

    function movePill(btn) {
        if (!switcherPill || !btn) return;
        switcherPill.style.width = `${btn.offsetWidth}px`;
        switcherPill.style.transform = `translateX(${btn.offsetLeft - 4}px)`;
    }

    const activeBtn = document.querySelector(".switch-btn.active");
    if (activeBtn) requestAnimationFrame(() => movePill(activeBtn));
    window.addEventListener("resize", () => movePill(document.querySelector(".switch-btn.active")));

    switchBtns.forEach((btn) => {
        btn.addEventListener("click", () => {
            switchBtns.forEach((b) => b.classList.remove("active"));
            btn.classList.add("active");
            movePill(btn);

            const target = btn.dataset.view;
            viewPanels.forEach((p) => p.classList.toggle("active", p.id === `view-${target}`));
        });
    });

    // ==========================================
    // 3. STUDIO: UPLOAD, FILTERS, LOUPE & SCAN
    // ==========================================
    const uploadArea = document.getElementById("upload-area");
    const imageInput = document.getElementById("image-input");
    const selectButton = document.getElementById("select-image");
    const batchInput = document.getElementById("batch-input");
    const selectBatchBtn = document.getElementById("select-batch");
    const batchPanel = document.getElementById("batch-panel");
    const batchStatus = document.getElementById("batch-status");
    const batchTbody = document.getElementById("batch-tbody");
    const batchExportBtn = document.getElementById("batch-export-csv");
    const videoInput = document.getElementById("video-input");
    const selectVideoBtn = document.getElementById("select-video");
    const videoResult = document.getElementById("video-result");
    const emptyState = document.getElementById("upload-empty-state");
    const previewContainer = document.getElementById("image-preview-container");
    const previewFrame = document.getElementById("preview-frame");
    const forensicsCanvas = document.getElementById("forensics-canvas");
    const fCtx = forensicsCanvas.getContext("2d", { willReadFrequently: true });
    const loupe = document.getElementById("loupe");
    const lensModes = document.getElementById("lens-modes");
    const filenameEl = document.getElementById("selected-filename");
    const removeButton = document.getElementById("remove-image");
    const analyzeButton = document.getElementById("analyze-image");
    const scanOverlay = document.getElementById("scan-overlay");
    const verdictIdle = document.getElementById("verdict-idle");
    const resultContainer = document.getElementById("analysis-result");
    const historyStrip = document.getElementById("history-strip");
    const historyItems = document.getElementById("history-items");
    const heatmapBtn = document.getElementById("heatmap-btn");
    const splitToggle = document.getElementById("split-toggle");
    const splitHandle = document.getElementById("split-handle");
    const urlForm = document.getElementById("url-scan-form");
    const urlInput = document.getElementById("url-input");
    const urlBtn = document.getElementById("url-scan-btn");
    const urlError = document.getElementById("url-error");
    const reelForm = document.getElementById("reel-scan-form");
    const reelInput = document.getElementById("reel-input");
    const reelBtn = document.getElementById("reel-scan-btn");

    let selectedFile = null;
    let loadedImg = null;
    let currentDataURL = null;
    let currentHeatmapImg = null;
    let activeFilter = "original";
    let splitMode = false;
    let splitRatio = 0.5;
    let draggingSplit = false;

    function buildFilteredCanvas(mode, cw, ch) {
        const off = document.createElement("canvas");
        off.width = cw;
        off.height = ch;
        const oCtx = off.getContext("2d", { willReadFrequently: true });
        oCtx.drawImage(loadedImg, 0, 0, cw, ch);

        if (mode === "original") return off;

        if (mode === "heatmap" && currentHeatmapImg) {
            oCtx.drawImage(currentHeatmapImg, 0, 0, cw, ch);
            return off;
        }

        const imgData = oCtx.getImageData(0, 0, cw, ch);
        const d = imgData.data;
        const copy = new Uint8ClampedArray(d);

        for (let y = 1; y < ch - 1; y++) {
            for (let x = 1; x < cw - 1; x++) {
                const idx = (y * cw + x) * 4;
                if (mode === "edges") {
                    const gx = -copy[idx - 4] + copy[idx + 4];
                    const gy = -copy[idx - cw * 4] + copy[idx + cw * 4];
                    const mag = Math.min(255, Math.hypot(gx, gy) * 2.2);
                    d[idx] = mag;
                    d[idx + 1] = mag * 0.35;
                    d[idx + 2] = 0;
                } else if (mode === "noise") {
                    for (let c = 0; c < 3; c++) {
                        const avg = (copy[idx - 4 + c] + copy[idx + 4 + c] + copy[idx - cw * 4 + c] + copy[idx + cw * 4 + c]) * 0.25;
                        d[idx + c] = Math.min(255, Math.abs(copy[idx + c] - avg) * 9);
                    }
                }
            }
        }
        oCtx.putImageData(imgData, 0, 0);
        return off;
    }

    function renderFilter(mode) {
        if (!loadedImg) return;
        activeFilter = mode;
        const maxW = 540;
        const maxH = 400;
        const scale = Math.min(maxW / loadedImg.width, maxH / loadedImg.height, 1);
        const cw = Math.round(loadedImg.width * scale);
        const ch = Math.round(loadedImg.height * scale);
        forensicsCanvas.width = cw;
        forensicsCanvas.height = ch;

        const filtered = buildFilteredCanvas(mode, cw, ch);

        if (!splitMode || mode === "original") {
            fCtx.drawImage(filtered, 0, 0);
            splitHandle.hidden = true;
            return;
        }

        const splitX = Math.round(cw * splitRatio);
        fCtx.drawImage(loadedImg, 0, 0, cw, ch);
        fCtx.save();
        fCtx.beginPath();
        fCtx.rect(splitX, 0, cw - splitX, ch);
        fCtx.clip();
        fCtx.drawImage(filtered, 0, 0);
        fCtx.restore();

        splitHandle.hidden = false;
        const cRect = forensicsCanvas.getBoundingClientRect();
        const fRect = previewFrame.getBoundingClientRect();
        const leftPx = (cRect.left - fRect.left) + cRect.width * splitRatio;
        splitHandle.style.left = `${leftPx}px`;
    }

    document.querySelectorAll(".lens-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            if (btn.disabled) return;
            document.querySelectorAll(".lens-btn").forEach((b) => b.classList.remove("active"));
            btn.classList.add("active");
            renderFilter(btn.dataset.filter);
        });
    });

    splitToggle.addEventListener("click", () => {
        splitMode = !splitMode;
        splitToggle.classList.toggle("active", splitMode);
        if (splitMode && activeFilter === "original") {
            const edgesBtn = document.querySelector('.lens-btn[data-filter="edges"]');
            if (edgesBtn) edgesBtn.click();
        } else {
            renderFilter(activeFilter);
        }
    });

    splitHandle.addEventListener("pointerdown", () => { draggingSplit = true; });
    window.addEventListener("pointerup", () => { draggingSplit = false; });
    window.addEventListener("pointermove", (e) => {
        if (!draggingSplit) return;
        const rect = forensicsCanvas.getBoundingClientRect();
        if (!rect.width) return;
        splitRatio = Math.max(0.05, Math.min(0.95, (e.clientX - rect.left) / rect.width));
        renderFilter(activeFilter);
    }, { passive: true });

    // Interactive Pixel Loupe (disabled in Split mode) & Hover Split Slider
    previewFrame.addEventListener("pointermove", (e) => {
        if (!currentDataURL) return;
        const rect = forensicsCanvas.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        if (x < 0 || y < 0 || x > rect.width || y > rect.height) {
            loupe.hidden = true;
            return;
        }
        if (splitMode && activeFilter !== "original") {
            loupe.hidden = true;
            splitRatio = Math.max(0.05, Math.min(0.95, x / rect.width));
            renderFilter(activeFilter);
            return;
        }
        loupe.hidden = false;
        const frameRect = previewFrame.getBoundingClientRect();
        loupe.style.left = `${e.clientX - frameRect.left}px`;
        loupe.style.top = `${e.clientY - frameRect.top}px`;
        loupe.style.backgroundImage = `url(${currentDataURL})`;
        loupe.style.backgroundSize = `${rect.width * 2.4}px ${rect.height * 2.4}px`;
        loupe.style.backgroundPosition = `${-x * 2.4 + 60}px ${-y * 2.4 + 60}px`;
    });
    previewFrame.addEventListener("pointerleave", () => { loupe.hidden = true; });

    function setPreviewDataURL(dataURL, name) {
        currentDataURL = dataURL;
        currentHeatmapImg = null;
        heatmapBtn.disabled = true;
        splitMode = false;
        splitToggle.classList.remove("active");
        splitHandle.hidden = true;
        filenameEl.textContent = name;

        const img = new Image();
        img.onload = () => {
            loadedImg = img;
            emptyState.hidden = true;
            previewContainer.hidden = false;
            lensModes.hidden = false;
            document.querySelectorAll(".lens-btn").forEach((b, i) => b.classList.toggle("active", i === 0));
            renderFilter("original");
        };
        img.src = currentDataURL;
    }

    function loadFile(file) {
        if (!file || !["image/jpeg", "image/png", "image/webp"].includes(file.type)) return;
        if (batchPanel) batchPanel.hidden = true;
        if (videoResult) videoResult.hidden = true;
        selectedFile = file;
        const reader = new FileReader();
        reader.onload = (ev) => setPreviewDataURL(ev.target.result, file.name || "pasted-image.png");
        reader.readAsDataURL(file);
    }

    function resetStudio() {
        selectedFile = null;
        loadedImg = null;
        currentDataURL = null;
        currentHeatmapImg = null;
        heatmapBtn.disabled = true;
        splitMode = false;
        splitToggle.classList.remove("active");
        splitHandle.hidden = true;
        imageInput.value = "";
        previewContainer.hidden = true;
        lensModes.hidden = true;
        emptyState.hidden = false;
        resultContainer.hidden = true;
        verdictIdle.hidden = false;
    }

    function displayResult(data) {
        verdictIdle.hidden = true;
        resultContainer.hidden = false;

        const ai = Math.max(0, Math.min(100, Number(data.ai_probability) || 0));
        const real = Math.max(0, Math.min(100, Number(data.real_probability) || 0));
        const isAI = data.prediction === "AI_GENERATED";
        const circ = 2 * Math.PI * 52;
        const mainPct = isAI ? ai : real;
        const offset = circ - (mainPct / 100) * circ;
        const strokeColor = isAI ? "#dc2626" : "#059669";

        const models = data.models || {};
        const modelRows = [
            ["Modern AI ViT (40%)", models.modern_ai],
            ["CLIP ViT-B/16 (39%)", models.clip_vit_b16],
            ["EfficientNet-B0 (10.5%)", models.efficientnet_b0],
            ["ViT-Tiny (10.5%)", models.vit_tiny],
        ]
            .filter(([, v]) => typeof v === "number")
            .map(([name, val]) => `
                <div class="vote-row">
                    <span>${name}</span>
                    <div class="vote-track"><div class="vote-fill ${val >= 36 ? "ai" : "real"}" style="width:${val}%"></div></div>
                    <strong>${val.toFixed(1)}%</strong>
                </div>
            `)
            .join("");

        if (data.heatmap) {
            const hImg = new Image();
            hImg.onload = () => {
                currentHeatmapImg = hImg;
                heatmapBtn.disabled = false;
            };
            hImg.src = data.heatmap;
        }

        const meta = data.metadata || {};
        const prov = meta.provenance || {};
        const provDetected = prov.status && prov.status !== "NONE";
        const camera = [meta.camera_make, meta.camera_model].filter(Boolean).join(" ") || "None";
        const tagPills = (prov.signals || [])
            .map((s) => `<span class="prov-pill">${s}</span>`)
            .join("");
        const exifHtml = data.metadata ? `
            <div class="exif-box">
                <div class="exif-head">
                    <span class="mono-tag">PROVENANCE &amp; EXIF</span>
                    <span class="prov-info-tip" title="${prov.synthid_note || ""}">ⓘ SynthID Note</span>
                </div>
                <div class="prov-banner ${provDetected ? "detected" : "none"}">
                    <strong>${prov.summary || "No Provenance Metadata"}</strong>
                    ${tagPills ? `<div class="prov-pills">${tagPills}</div>` : ""}
                </div>
                <div class="exif-grid">
                    <div class="exif-cell"><span>FORMAT / SIZE</span><strong>${meta.format} · ${meta.size_kb} KB</strong></div>
                    <div class="exif-cell"><span>RESOLUTION</span><strong>${meta.width} × ${meta.height}</strong></div>
                    <div class="exif-cell"><span>CAMERA EXIF</span><strong>${meta.exif_present ? camera : "Stripped / None"}</strong></div>
                    <div class="exif-cell"><span>SHA-256</span><strong>${meta.sha256_short}…</strong></div>
                    ${meta.software ? `<div class="exif-cell"><span>SOFTWARE</span><strong>${meta.software}</strong></div>` : ""}
                    ${meta.png_ai_tags?.length ? `<div class="exif-cell"><span>AI TAGS</span><strong>${meta.png_ai_tags.join(", ")}</strong></div>` : ""}
                </div>
            </div>
        ` : "";

        resultContainer.innerHTML = `
            <div class="gauge-row">
                <div class="gauge-wrap">
                    <svg viewBox="0 0 124 124" class="gauge-svg">
                        <circle cx="62" cy="62" r="52" class="gauge-bg"></circle>
                        <circle cx="62" cy="62" r="52" class="gauge-fill"
                            style="stroke:${strokeColor};stroke-dasharray:${circ};stroke-dashoffset:${offset};"></circle>
                    </svg>
                    <div class="gauge-center">
                        <strong>${mainPct.toFixed(1)}%</strong>
                        <span>${isAI ? "AI CONF" : "REAL CONF"}</span>
                    </div>
                </div>
                <div>
                    <span class="verdict-badge ${isAI ? "ai" : "real"}">${data.provenance_override ? "AI PROVENANCE VERIFIED" : (isAI ? "AI GENERATED" : "LIKELY REAL")}</span>
                    <h3 class="verdict-title">${data.provenance_override ? "AI Provenance Confirmed" : (isAI ? "Synthetic Patterns Found" : "Authentic Imagery")}</h3>
                    <p class="verdict-sub">${data.provenance_override ? `Embedded C2PA/IPTC metadata confirmed AI origin (visual-only AI score: ${Number(data.visual_ai_probability || 0).toFixed(1)}%).` : "Evaluated via CLIP ViT-B/16, EfficientNet-B0 &amp; ViT-Tiny."}</p>
                </div>
            </div>
            <div class="prob-bars">
                <div class="prob-item">
                    <div class="prob-top"><span>AI PROBABILITY</span><strong>${ai.toFixed(2)}%</strong></div>
                    <div class="prob-track"><div class="prob-fill ai" style="width:${ai}%"></div></div>
                </div>
                <div class="prob-item">
                    <div class="prob-top"><span>REAL PROBABILITY</span><strong>${real.toFixed(2)}%</strong></div>
                    <div class="prob-track"><div class="prob-fill real" style="width:${real}%"></div></div>
                </div>
            </div>
            ${modelRows ? `<div class="model-votes"><span class="mono-tag">INDIVIDUAL MODEL AI SCORES</span>${modelRows}</div>` : ""}
            ${exifHtml}
        `;

        if (currentDataURL) {
            historyStrip.hidden = false;
            const chip = document.createElement("div");
            chip.className = "history-chip";
            chip.innerHTML = `<img src="${currentDataURL}" alt=""><span>${isAI ? "AI" : "REAL"} · ${mainPct.toFixed(0)}%</span>`;
            historyItems.prepend(chip);
        }
    }

    let batchResults = [];

    async function runBatchScan(files) {
        const valid = [...files].filter((f) => ["image/jpeg", "image/png", "image/webp"].includes(f.type)).slice(0, 25);
        if (!valid.length || !batchPanel) return;

        batchResults = [];
        batchTbody.replaceChildren();
        verdictIdle.hidden = true;
        resultContainer.hidden = true;
        batchPanel.hidden = false;
        batchExportBtn.hidden = true;

        for (let i = 0; i < valid.length; i++) {
            const file = valid[i];
            batchStatus.textContent = `BATCH SCAN // ${i + 1} / ${valid.length} (${file.name})`;
            const fd = new FormData();
            fd.append("image", file);
            try {
                const res = await fetch("/api/analyze", { method: "POST", body: fd });
                const data = await res.json();
                if (res.ok && data.success) {
                    const isAI = data.prediction === "AI_GENERATED";
                    const clipScore = data.models?.clip_vit_b16 ?? 0;
                    const prov = data.metadata?.provenance?.status || "NONE";
                    const rowObj = {
                        filename: file.name,
                        prediction: data.prediction,
                        ai_probability: data.ai_probability,
                        real_probability: data.real_probability,
                        clip_ai_probability: clipScore,
                        provenance: prov,
                    };
                    batchResults.push(rowObj);

                    const tr = document.createElement("tr");
                    tr.innerHTML = `
                        <td title="${file.name}">${file.name.slice(0, 20)}</td>
                        <td><span class="batch-tag ${isAI ? "ai" : "real"}">${isAI ? "AI" : "REAL"}</span></td>
                        <td>${Number(data.ai_probability).toFixed(1)}%</td>
                        <td>${Number(clipScore).toFixed(1)}%</td>
                        <td>${prov}</td>
                    `;
                    batchTbody.appendChild(tr);
                }
            } catch {
                // Skip failed file in batch
            }
        }
        batchStatus.textContent = `BATCH COMPLETE // ${batchResults.length} SCANNED`;
        if (batchResults.length) batchExportBtn.hidden = false;
    }

    if (selectBatchBtn && batchInput) {
        selectBatchBtn.addEventListener("click", () => batchInput.click());
        batchInput.addEventListener("change", () => {
            if (batchInput.files.length) runBatchScan(batchInput.files);
            batchInput.value = "";
        });
    }

    if (batchExportBtn) {
        batchExportBtn.addEventListener("click", () => {
            if (!batchResults.length) return;
            const header = "filename,prediction,ai_probability,real_probability,clip_ai_probability,provenance";
            const lines = batchResults.map((r) =>
                `"${r.filename.replace(/"/g, '""')}",${r.prediction},${r.ai_probability},${r.real_probability},${r.clip_ai_probability},${r.provenance}`
            );
            const blob = new Blob([[header, ...lines].join("\n")], { type: "text/csv;charset=utf-8;" });
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = "veritas_batch_results.csv";
            a.click();
            URL.revokeObjectURL(url);
        });
    }

    function renderVideoResult(d, displayName) {
        const isAI = d.prediction === "AI_GENERATED";
        const circ = 2 * Math.PI * 52;
        const mainPct = isAI ? d.mean_ai_probability : d.real_probability;
        const offset = circ - (mainPct / 100) * circ;
        const strokeColor = isAI ? "#f43f5e" : "#10b981";

        const barsHtml = (d.timeline || []).map((f) => `
            <div class="frame-bar-col" title="Frame ${f.frame_index} (${f.time_sec}s): ${f.ai_prob}% AI">
                <div class="frame-bar ${f.ai_prob >= 36 ? "ai" : "real"}" style="height:${Math.max(5, f.ai_prob)}%"></div>
                <span>${f.time_sec}s</span>
            </div>
        `).join("");

        const reelInfo = d.reel_meta
            ? `${d.reel_meta.platform} · @${d.reel_meta.uploader} · `
            : "";

        videoResult.innerHTML = `
            <div class="gauge-row">
                <div class="gauge-wrap">
                    <svg viewBox="0 0 124 124" class="gauge-svg">
                        <circle cx="62" cy="62" r="52" class="gauge-bg"></circle>
                        <circle cx="62" cy="62" r="52" class="gauge-fill"
                            style="stroke:${strokeColor};stroke-dasharray:${circ};stroke-dashoffset:${offset};"></circle>
                    </svg>
                    <div class="gauge-center">
                        <strong>${mainPct.toFixed(1)}%</strong>
                        <span>${isAI ? "AVG AI" : "AVG REAL"}</span>
                    </div>
                </div>
                <div>
                    <span class="verdict-badge ${isAI ? "ai" : "real"}">${isAI ? "VIDEO DEEPFAKE / AI" : "LIKELY REAL VIDEO"}</span>
                    <h3 class="verdict-title">${displayName}</h3>
                    <p class="verdict-sub">${reelInfo}${d.sampled_frames} frames · ${d.video_meta?.duration_sec || 0}s · ${d.video_meta?.width}×${d.video_meta?.height}</p>
                </div>
            </div>
            <div class="video-metrics-grid">
                <div class="video-stat"><span>TEMPORAL CONSISTENCY</span><strong>${d.temporal_consistency}%</strong></div>
                <div class="video-stat"><span>PEAK FRAME AI</span><strong>${d.peak_ai_probability}%</strong></div>
                <div class="video-stat"><span>AI FRAME RATIO</span><strong>${d.ai_frame_ratio}%</strong></div>
                <div class="video-stat"><span>TEMPORAL FLICKER</span><strong>${d.temporal_flicker}%</strong></div>
            </div>
            <div class="frame-timeline">
                <span class="mono-tag">FRAME-BY-FRAME AI PROBABILITY TIMELINE</span>
                <div class="frame-bars">${barsHtml}</div>
            </div>
        `;
    }

    function startVideoLoader(titleText) {
        verdictIdle.hidden = true;
        resultContainer.hidden = true;
        if (batchPanel) batchPanel.hidden = true;
        videoResult.hidden = false;
        videoResult.innerHTML = `
            <div class="video-loader">
                <div class="radar-ring">
                    <div class="eq-bars"><span></span><span></span><span></span><span></span><span></span></div>
                </div>
                <h3>${titleText}</h3>
                <p id="video-loader-step">EXTRACTING MEDIA STREAM…</p>
            </div>
        `;
        const steps = [
            "EXTRACTING MEDIA STREAM…",
            "DECODING 12 EVENLY SPACED FRAMES…",
            "RUNNING 3-BACKBONE GPU INFERENCE…",
            "COMPUTING TEMPORAL FLICKER & CONSISTENCY…"
        ];
        let idx = 0;
        return setInterval(() => {
            idx = (idx + 1) % steps.length;
            const el = document.getElementById("video-loader-step");
            if (el) el.textContent = steps[idx];
        }, 900);
    }

    if (reelForm) {
        reelForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            const url = reelInput.value.trim();
            if (!url) return;
            urlError.hidden = true;
            reelBtn.disabled = true;
            reelBtn.textContent = "Fetching…";

            const timer = startVideoLoader("Analyzing Social Reel");

            try {
                const res = await fetch("/api/analyze-reel", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ url }),
                });
                const d = await res.json();
                clearInterval(timer);
                if (!res.ok || !d.success) {
                    videoResult.innerHTML = `<div class="video-loader"><h3>Reel Unavailable</h3><p style="color:var(--coral)">${d.error || "Reel scan failed."}</p></div>`;
                } else {
                    renderVideoResult(d, d.reel_meta?.title || "Social Media Reel");
                }
            } catch {
                clearInterval(timer);
                videoResult.innerHTML = `<div class="video-loader"><h3>Connection Error</h3><p style="color:var(--coral)">Network error while analyzing reel.</p></div>`;
            } finally {
                reelBtn.disabled = false;
                reelBtn.textContent = "Scan Reel";
            }
        });
    }

    if (selectVideoBtn && videoInput && videoResult) {
        selectVideoBtn.addEventListener("click", () => videoInput.click());
        videoInput.addEventListener("change", async () => {
            const file = videoInput.files[0];
            videoInput.value = "";
            if (!file) return;

            const timer = startVideoLoader(file.name);

            const fd = new FormData();
            fd.append("video", file);
            try {
                const res = await fetch("/api/analyze-video", { method: "POST", body: fd });
                const d = await res.json();
                clearInterval(timer);
                if (!res.ok || !d.success) {
                    videoResult.innerHTML = `<div class="video-loader"><h3>Video Error</h3><p style="color:var(--coral)">${d.error || "Video scan failed."}</p></div>`;
                    return;
                }
                renderVideoResult(d, file.name);
            } catch {
                clearInterval(timer);
                videoResult.innerHTML = `<div class="video-loader"><h3>Connection Error</h3><p style="color:var(--coral)">Unable to reach video inference server.</p></div>`;
            }
        });
    }

    selectButton.addEventListener("click", () => imageInput.click());
    imageInput.addEventListener("change", () => loadFile(imageInput.files[0]));
    removeButton.addEventListener("click", resetStudio);

    uploadArea.addEventListener("dragover", (e) => { e.preventDefault(); uploadArea.classList.add("is-dragging"); });
    uploadArea.addEventListener("dragleave", () => uploadArea.classList.remove("is-dragging"));
    uploadArea.addEventListener("drop", (e) => {
        e.preventDefault();
        uploadArea.classList.remove("is-dragging");
        if (e.dataTransfer.files.length) loadFile(e.dataTransfer.files[0]);
    });

    window.addEventListener("paste", (e) => {
        for (const item of e.clipboardData?.items || []) {
            if (item.type.startsWith("image/")) {
                loadFile(item.getAsFile());
                break;
            }
        }
    });

    if (urlForm) {
        urlForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            const url = urlInput.value.trim();
            if (!url) return;
            urlError.hidden = true;
            urlBtn.disabled = true;
            urlBtn.textContent = "Fetching…";
            try {
                const res = await fetch("/api/analyze-url", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ url }),
                });
                const data = await res.json();
                if (!res.ok || !data.success) {
                    urlError.textContent = data.error || "Failed to scan URL.";
                    urlError.hidden = false;
                } else {
                    if (data.image_data_url) {
                        setPreviewDataURL(data.image_data_url, url.split("/").pop().split("?")[0] || "remote-image.jpg");
                    }
                    displayResult(data);
                }
            } catch {
                urlError.textContent = "Network error while fetching image URL.";
                urlError.hidden = false;
            } finally {
                urlBtn.disabled = false;
                urlBtn.textContent = "Scan URL";
            }
        });
    }

    analyzeButton.addEventListener("click", async () => {
        if (!selectedFile) return;
        analyzeButton.disabled = true;
        scanOverlay.hidden = false;

        const hudEl = document.getElementById("scan-hud-text");
        const steps = [
            "CLIP ViT-B/16 SEMANTIC SCAN…",
            "EFFICIENTNET-B0 TEXTURE PASS…",
            "ViT-TINY GLOBAL ATTENTION…",
            "C2PA / EXIF PROVENANCE PROBE…",
        ];
        let stepIdx = 0;
        if (hudEl) hudEl.textContent = steps[0];
        const hudTimer = setInterval(() => {
            stepIdx = (stepIdx + 1) % steps.length;
            if (hudEl) hudEl.textContent = steps[stepIdx];
        }, 420);

        const formData = new FormData();
        formData.append("image", selectedFile);

        try {
            const res = await fetch("/api/analyze", { method: "POST", body: formData });
            const data = await res.json();
            if (res.ok && data.success) displayResult(data);
        } finally {
            clearInterval(hudTimer);
            scanOverlay.hidden = true;
            analyzeButton.disabled = false;
        }
    });

    // ==========================================
    // 4. INTERACTIVE THRESHOLD LAB & ARCHITECTURE
    // ==========================================
    const slider = document.getElementById("sim-slider");
    function updateSim(t) {
        document.getElementById("sim-threshold-val").textContent = `${t}%`;
        const delta = (t - 36) / 44;
        const acc = Math.max(88, 95.36 - Math.abs(t - 36) * 0.14);
        const prec = Math.min(99.5, Math.max(88, 96.84 + delta * 2.8));
        const rec = Math.min(98.5, Math.max(76, 92.76 - delta * 14));
        const fpr = Math.max(0.3, 1.37 - delta * 1.1);
        document.getElementById("sim-acc").textContent = `${acc.toFixed(2)}%`;
        document.getElementById("sim-prec").textContent = `${prec.toFixed(2)}%`;
        document.getElementById("sim-rec").textContent = `${rec.toFixed(2)}%`;
        document.getElementById("sim-fpr").textContent = `${fpr.toFixed(2)}%`;

        const totalReal = 4405;
        const totalAI = 3633;
        const fp = Math.round(totalReal * Math.max(0.005, 0.03 * (1 - delta)));
        const tn = totalReal - fp;
        const tp = Math.round(totalAI * (rec / 100));
        const fn = totalAI - tp;
        const elTn = document.getElementById("cm-tn");
        if (elTn) {
            elTn.textContent = tn.toLocaleString();
            document.getElementById("cm-fp").textContent = fp.toLocaleString();
            document.getElementById("cm-fn").textContent = fn.toLocaleString();
            document.getElementById("cm-tp").textContent = tp.toLocaleString();
        }
    }

    if (slider) {
        slider.addEventListener("input", () => {
            document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
            updateSim(Number(slider.value));
        });
        document.querySelectorAll(".preset-btn").forEach((btn) => {
            btn.addEventListener("click", () => {
                document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
                btn.classList.add("active");
                slider.value = btn.dataset.thr;
                updateSim(Number(btn.dataset.thr));
            });
        });
    }

    const genData = [
        ["Flux Portraits", 100.0], ["Real Faces", 100.0], ["BigGAN", 100.0],
        ["Modern AI", 100.0], ["Modern Real", 99.81], ["SD 1.5", 99.5],
        ["Wukong", 99.5], ["Screenshots", 98.63], ["DALL-E 3", 98.0],
        ["Midjourney", 97.0], ["GPT-Image-1", 93.0], ["VQDM", 87.5]
    ];
    const genBars = document.getElementById("gen-bars");
    if (genBars) {
        genBars.innerHTML = genData.map(([name, val]) => `
            <div class="gen-row">
                <span>${name}</span>
                <div class="gen-track"><div class="gen-fill" style="width:${val}%"></div></div>
                <strong>${val.toFixed(1)}%</strong>
            </div>
        `).join("");
    }

    const modelDetails = {
        clip: {
            tag: "PRIMARY BACKBONE · 65% ENSEMBLE WEIGHT",
            title: "CLIP ViT-B/16",
            desc: "OpenAI contrastive vision-language transformer fine-tuned on 42,731 multi-domain images (Tiny-GenImage, Screenshots, Modern AI, Flux.1-dev, GPT-Image-1, DALL-E 3). Trained with screenshot & low-res thumbnail simulation.",
            acc: "95.36%", f1: "94.76%", auc: "0.9887",
            extra: [
                ["TRAINING CORPUS", "42,731 Images (v5)"],
                ["AUGMENTATION", "ScreenshotSim + JPEG(40-96)"],
                ["INPUT ADAPTER", "ImageNet → CLIP Norm"],
                ["INFERENCE", "2-View TTA (Crop + Full)"]
            ]
        },
        effnet: {
            tag: "LOCAL TEXTURE CNN · 17.5% ENSEMBLE WEIGHT",
            title: "EfficientNet-B0",
            desc: "Compound-scaled convolutional network with full-backbone fine-tuning, JPEG recompression, and Grad-CAM saliency attribution for pixel-level artifacts.",
            acc: "88.89%", f1: "86.90%", auc: "0.9436",
            extra: [
                ["ROLE", "Local Texture + Grad-CAM"],
                ["GRAD-CAM LAYER", "features[-1] Conv Block"],
                ["OPTIMIZER", "AdamW + Cosine Warmup"],
                ["PRECISION", "AMP FP16 CUDA"]
            ]
        },
        vit: {
            tag: "GLOBAL ATTENTION · 17.5% ENSEMBLE WEIGHT",
            title: "ViT-Tiny",
            desc: "Lightweight 16×16 patch transformer modeling global spatial coherence, lighting consistency, and symmetry across the full frame.",
            acc: "88.40%", f1: "86.14%", auc: "0.9358",
            extra: [
                ["PATCH SIZE", "16 × 16 Pixels"],
                ["ATTENTION", "Global Self-Attention"],
                ["ROLE", "Spatial Coherence"],
                ["PRECISION", "AMP FP16 CUDA"]
            ]
        }
    };

    const inspector = document.getElementById("arch-inspector");
    function showModel(key) {
        const m = modelDetails[key];
        if (!m || !inspector) return;
        const extraHtml = m.extra.map(([k, v]) => `<div><span>${k}</span><strong>${v}</strong></div>`).join("");
        inspector.innerHTML = `
            <span class="mono-tag accent-cyan">${m.tag}</span>
            <h2>${m.title}</h2>
            <p>${m.desc}</p>
            <div class="arch-specs">
                <div><span>Val Accuracy</span><strong>${m.acc}</strong></div>
                <div><span>F1 Score</span><strong>${m.f1}</strong></div>
                <div><span>ROC-AUC</span><strong>${m.auc}</strong></div>
            </div>
            <div class="arch-pipeline">
                <span class="mono-tag">TECHNICAL SPECIFICATIONS</span>
                <div class="arch-pipeline-grid">${extraHtml}</div>
            </div>
        `;
    }
    showModel("clip");
    document.querySelectorAll(".node-card").forEach((card) => {
        card.addEventListener("click", () => {
            document.querySelectorAll(".node-card").forEach((c) => c.classList.remove("active"));
            card.classList.add("active");
            showModel(card.dataset.model);
        });
    });

    // ==========================================
    // 5. PROJECT TIMELINE & REALTIME PROGRESS
    // ==========================================
    const timelinePhases = [
        { phase: "PHASE 01", status: "completed", title: "Project Foundation", desc: "Defined VERITAS as a Deepfake-Aware Digital Trust Platform with uncertainty-aware assessment.", metric: "Architecture & Goals Locked", bullets: ["Established core digital trust & authenticity mission", "Selected Deep Learning, Nature-Inspired Algorithms & Web stack"] },
        { phase: "PHASE 02", status: "completed", title: "Environment & CUDA Setup", desc: "Configured PyTorch 2.11 + CUDA 12.8 on NVIDIA RTX 3050 6GB with modular data/ai/web layout.", metric: "GPU Acceleration Active", bullets: ["CUDA 12.8 GPU training & inference pipeline", "Modular structure for datasets, models, experiments & web"] },
        { phase: "PHASE 03", status: "completed", title: "Tiny-GenImage Engineering", desc: "Prepared 28,000 balanced images across Real + 7 AI generators.", metric: "28,000 Base Images", bullets: ["ADM, BigGAN, GLIDE, Midjourney, SD 1.5, VQDM, Wukong", "Created train, dev validation & official validation splits"] },
        { phase: "PHASE 04", status: "completed", title: "Initial DL Baselines", desc: "Implemented and benchmarked initial EfficientNet-B0 and ViT-Tiny classifiers.", metric: "~74.6% Baseline Acc", bullets: ["EfficientNet-B0 baseline & partial fine-tuning", "ViT-Tiny baseline & generator-wise error breakdown"] },
        { phase: "PHASE 05", status: "completed", title: "Ensemble & GA Optimization", desc: "Combined EfficientNet-B0 + ViT-Tiny via soft voting and Genetic Algorithm weight tuning.", metric: "79.61% Official Val Acc", bullets: ["Weighted probability soft-voting fusion", "Multi-seed GA weight & threshold optimization"] },
        { phase: "PHASE 06", status: "completed", title: "Research & Leakage Audits", desc: "Ran 33+ experiments: calibration, temperature scaling, bootstrap CIs, and SHA-256 duplicate audits.", metric: "33+ Experiments Logged", bullets: ["ROC-AUC, PR curves & temperature scaling calibration", "Exact SHA-256 & perceptual split leakage audits"] },
        { phase: "PHASE 07", status: "completed", title: "Unseen-Generator Research", desc: "Evaluated leave-one-generator-out (Midjourney) splits and distribution shift sensitivity.", metric: "Zero-Leakage Splits", bullets: ["Held-out Midjourney generalization split (Exp 34)", "Analyzed model disagreement & confidence shifts"] },
        { phase: "PHASE 08", status: "completed", title: "Full-Backbone Retraining (v2)", desc: "Unfroze all layers with cosine warmup, AMP FP16, JPEG augmentation & aspect-preserving crops.", metric: "88.48% Acc · 0.9418 AUC", bullets: ["10-epoch full fine-tuning for EfficientNet-B0 & ViT-Tiny", "Aspect-preserving Resize(256)+CenterCrop(224)"] },
        { phase: "PHASE 09", status: "completed", title: "Screenshot Domain Fix", desc: "Benchmarked 920 screenshots and trained on leak-free screenshot splits to eliminate UI false positives.", metric: "79.4% → 1.37% UI FPR", bullets: ["644 train / 138 val / 146 unseen holdout screenshots", "UI false-positive rate dropped from 79.43% to 1.37%"] },
        { phase: "PHASE 10", status: "completed", title: "CLIP ViT-B/16 Integration (v3)", desc: "Added OpenAI CLIP ViT-B/16 + 13,999 modern AI-vs-Real images into a 3-model ensemble.", metric: "95.22% Acc · 0.9846 AUC", bullets: ["Added vit_base_patch16_clip_224.openai backbone", "99.93% accuracy on 1,400 unseen modern holdout images"] },
        { phase: "PHASE 11", status: "completed", title: "Flux, GPT-Image-1 & TTA (v5)", desc: "Trained on Flux.1-dev, DALL-E 3, GPT-Image-1 & Real Faces with screenshot simulation + 2-view TTA.", metric: "95.36% Acc · 0.9887 AUC", bullets: ["42,731 train / 8,038 val images across 10+ sources", "Flux 100%, DALL-E 3 98%, GPT-Image-1 93%, Real Faces 100%"] },
        { phase: "PHASE 12", status: "completed", title: "VERITAS Forensics OS Web App", desc: "Built Dark/Light Studio with HUD scan, CLIP 14×14 Heatmap, hover Split-Slider, Loupe & URL Scanner.", metric: "Live at 127.0.0.1:5000", bullets: ["Holographic HUD scan + CLIP blocks[-2] 14×14 Heatmap", "2.4× Pixel Loupe, Ctrl+V paste, URL Scanner & Threshold Lab"] },
        { phase: "PHASE 13", status: "in_progress", title: "Provenance & Frontier Research", desc: "IPTC/XMP/C2PA OpenAI & Google AI provenance fusion live; continuing stripped-metadata selfie research.", metric: "C2PA + Visual Fusion Live", bullets: ["Detects OpenAI, Google AI, IPTC & C2PA Content Credentials", "Ongoing research on stripped-metadata casual AI selfies"] }
    ];

    const tlGrid = document.getElementById("timeline-grid");
    function renderTimeline(filter = "all") {
        if (!tlGrid) return;
        const items = filter === "all" ? timelinePhases : timelinePhases.filter((p) => p.status === filter);
        tlGrid.innerHTML = items.map((p, idx) => `
            <div class="tl-item ${idx % 2 === 0 ? "left" : "right"} ${p.status}" style="--i:${idx}">
                <span class="tl-node"></span>
                <article class="tl-card">
                    <div class="tl-card-head">
                        <span class="tl-phase">${p.phase}</span>
                        <span class="tl-status ${p.status}">${p.status === "completed" ? "COMPLETED" : "IN PROGRESS"}</span>
                    </div>
                    <h3>${p.title}</h3>
                    <p>${p.desc}</p>
                    <ul class="tl-bullets">
                        ${p.bullets.map((b) => `<li>${b}</li>`).join("")}
                    </ul>
                    <div class="tl-metric">
                        <span>${p.metric}</span>
                        <span class="tl-expand-hint">Click for details ▾</span>
                    </div>
                </article>
            </div>
        `).join("");

        tlGrid.querySelectorAll(".tl-item").forEach((el) => {
            el.addEventListener("click", () => el.classList.toggle("expanded"));
        });
    }
    renderTimeline("all");

    document.querySelectorAll(".tl-filter").forEach((btn) => {
        btn.addEventListener("click", () => {
            document.querySelectorAll(".tl-filter").forEach((b) => b.classList.remove("active"));
            btn.classList.add("active");
            renderTimeline(btn.dataset.filter);
        });
    });
});
