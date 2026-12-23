import { app } from "/scripts/app.js";

/**
 * GNM v5.6 LIVEFIT UI Extensions (root-absolute `/scripts/app.js` so ComfyUI NEVER 404s):
 *  1. GNMAdjustFit        — Real-time 60 FPS Blender/Nuke-style Live Fit 3D Viewport + Play/Pause Scrubber
 *  2. GNMExpressionEditor — Interactive 68-Channel OpenXR Expression Editor & Peak Finder
 *  3. GNMVideoPreview     — Simple, reliable H.264 HTML5 <video controls loop autoplay muted> preview
 *  4. GNMExportSummary    — Monospace readout box for exported shot paths & stats
 */

function _qspBumpVersion(tag, kind) {
  const s = String(tag || "v001_001").trim();
  const m = s.match(/^[vV]?(\d+)_(\d+)$/);
  if (m) {
    let maj = parseInt(m[1], 10) || 1;
    let min = parseInt(m[2], 10) || 1;
    if (kind === "major") { maj += 1; min = 1; }
    else { min += 1; }
    return `v${String(maj).padStart(3, "0")}_${String(min).padStart(3, "0")}`;
  }
  const m2 = s.match(/^[vV]?(\d+)$/);
  if (m2) {
    const maj = (parseInt(m2[1], 10) || 1) + (kind === "major" ? 1 : 0);
    return kind === "major" ? `v${String(maj).padStart(3, "0")}_001` : `v${String(maj).padStart(3, "0")}_002`;
  }
  return kind === "major" ? "v002_001" : "v001_002";
}

function _qspEnsureVaultStyles() {
  if (document.getElementById("qspider-vault-styles")) return;
  const st = document.createElement("style");
  st.id = "qspider-vault-styles";
  st.textContent = `
    @keyframes qspCyanPulse {
      0%, 100% { box-shadow: 0 0 6px rgba(66,212,244,0.45), 0 0 14px rgba(66,212,244,0.20); transform: scale(1.0); }
      50% { box-shadow: 0 0 14px rgba(66,212,244,0.95), 0 0 26px rgba(66,212,244,0.45); transform: scale(1.05); }
    }
    @keyframes qspAmberPulse {
      0%, 100% { box-shadow: 0 0 5px rgba(245,158,11,0.4); opacity: 0.9; }
      50% { box-shadow: 0 0 12px rgba(245,158,11,0.85); opacity: 1.0; }
    }
    .qsp-logo-idle { opacity: 0.38; filter: grayscale(0.6); }
    .qsp-logo-loaded { opacity: 1.0; filter: none; animation: qspCyanPulse 2.4s ease-in-out infinite; }
    .qsp-logo-missing { opacity: 0.9; filter: sepia(0.6) hue-rotate(-10deg) saturate(1.8); animation: qspAmberPulse 1.8s ease-in-out infinite; }
  `;
  document.head.appendChild(st);
}

app.registerExtension({
  name: "GNM.LIVEFIT.v5_6",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    // 1. Export Summary readout box
    if (nodeData.name === "GNMExportSummary") {
      const origCreate = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        origCreate?.apply(this, arguments);
        const box = document.createElement("textarea");
        box.readOnly = true;
        box.placeholder = "Exported shot paths & stats will appear here after Node 5 runs...";
        box.style.cssText =
          "width:100%;height:170px;background:#0d1117;color:#86efac;border:1px solid #2b3547;border-radius:6px;padding:8px;font-family:monospace;font-size:11px;resize:vertical;box-sizing:border-box;";
        this._gnmSummaryBox = box;
        this.addDOMWidget("gnm_summary", "custom", box, { serialize: false });
      };
      const origExec = nodeType.prototype.onExecuted;
      nodeType.prototype.onExecuted = function (msg) {
        origExec?.apply(this, arguments);
        const text = msg?.text?.[0] || "";
        if (this._gnmSummaryBox && text) this._gnmSummaryBox.value = text;
      };
      return;
    }

    // 2. Simple HTML5 Video Preview
    if (nodeData.name === "GNMVideoPreview") {
      const origCreate = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        origCreate?.apply(this, arguments);
        const wrap = document.createElement("div");
        wrap.style.cssText =
          "display:flex;flex-direction:column;gap:4px;padding:6px;background:#0d1117;border:1px solid #2b3547;border-radius:8px;width:100%;box-sizing:border-box;";

        const label = document.createElement("div");
        label.textContent = "Run Node 5 to load H.264 video preview";
        label.style.cssText = "font-family:monospace;font-size:10px;color:#93c5fd;";

        const vid = document.createElement("video");
        vid.controls = true;
        vid.loop = true;
        vid.muted = true;
        vid.autoplay = true;
        vid.playsInline = true;
        vid.style.cssText =
          "width:100%;max-height:260px;background:#05070b;border-radius:5px;display:block;";

        wrap.append(label, vid);
        this._gnmLoadVideo = (data) => {
          if (!data?.url) {
            label.textContent = "Pass disabled on Node 5";
            vid.removeAttribute("src");
            vid.load();
            return;
          }
          label.textContent = data.label || "Preview";
          vid.src = data.url + `&t=${Date.now()}`;
          vid.load();
          vid.play().catch(() => {});
        };
        this.addDOMWidget("gnm_video_preview", "custom", wrap, { serialize: false });
      };
      const origExec = nodeType.prototype.onExecuted;
      nodeType.prototype.onExecuted = function (msg) {
        origExec?.apply(this, arguments);
        const d = msg?.gnm_video?.[0];
        if (d) this._gnmLoadVideo?.(d);
      };
      return;
    }

    // 3. Real-time 60 FPS Live Fit Viewport + Scrubber on GNMAdjustFit
    if (nodeData.name === "GNMAdjustFit") {
      const origCreate = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        origCreate?.apply(this, arguments);
        const node = this;

        const wrap = document.createElement("div");
        wrap.style.cssText =
          "display:flex;flex-direction:column;gap:6px;padding:7px;background:#0f131a;border:1px solid #262f40;border-radius:8px;color:#e5e7eb;font-family:sans-serif;font-size:11px;width:100%;box-sizing:border-box;";

        // Header + Mode Buttons
        const header = document.createElement("div");
        header.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:6px;";
        const title = document.createElement("span");
        title.textContent = "LIVE FIT 3D VIEWPORT";
        title.style.cssText = "font-family:monospace;font-size:10px;font-weight:bold;color:#60a5fa;letter-spacing:0.4px;";

        const modeRow = document.createElement("div");
        modeRow.style.cssText = "display:flex;gap:3px;";
        const modes = [
          { id: "solid", label: "Solid" },
          { id: "wire", label: "Wire" },
          { id: "dots", label: "Dots" },
          { id: "plate", label: "Plate" },
        ];
        let viewMode = "solid";
        const modeBtns = {};
        const updateModeButtons = () => {
          for (const m of modes) {
            const b = modeBtns[m.id];
            b.style.background = viewMode === m.id ? "#2563eb" : "#1f2937";
            b.style.color = viewMode === m.id ? "#fff" : "#cbd5e1";
          }
        };
        for (const m of modes) {
          const b = document.createElement("button");
          b.textContent = m.label;
          b.style.cssText =
            "border:none;border-radius:4px;padding:2px 7px;cursor:pointer;font-size:10px;font-weight:600;";
          b.onclick = () => {
            viewMode = m.id;
            updateModeButtons();
            scheduleRender();
          };
          modeBtns[m.id] = b;
          modeRow.appendChild(b);
        }
        updateModeButtons();
        header.append(title, modeRow);

        // Live Canvas Stage
        const stage = document.createElement("div");
        stage.style.cssText =
          "position:relative;width:100%;background:#07090e;border-radius:6px;overflow:hidden;border:1px solid #1e2636;display:flex;align-items:center;justify-content:center;min-height:220px;";

        const canvas = document.createElement("canvas");
        canvas.width = 512;
        canvas.height = 512;
        canvas.style.cssText =
          "width:100%;max-height:280px;object-fit:contain;display:block;cursor:grab;";

        const fallbackImg = document.createElement("img");
        fallbackImg.style.cssText =
          "width:100%;max-height:280px;object-fit:contain;display:none;";
        fallbackImg.alt = "Run Node 4 once to activate Live Fit 3D viewport";

        const hint = document.createElement("div");
        hint.textContent = "Run Node 4 once to load Live Fit snapshot";
        hint.style.cssText =
          "position:absolute;bottom:6px;left:8px;right:8px;text-align:center;font-family:monospace;font-size:10px;color:#94a3b8;pointer-events:none;background:rgba(7,9,14,0.65);padding:2px 6px;border-radius:4px;";

        stage.append(canvas, fallbackImg, hint);
        const ctx = canvas.getContext("2d");

        // Timeline Scrubber Bar
        const bar = document.createElement("div");
        bar.style.cssText = "display:flex;align-items:center;gap:6px;";
        const playBtn = document.createElement("button");
        playBtn.textContent = "Play";
        playBtn.style.cssText =
          "background:#1f6feb;color:#fff;border:none;border-radius:4px;padding:3px 9px;cursor:pointer;font-size:11px;";
        const frameSlider = document.createElement("input");
        frameSlider.type = "range";
        frameSlider.min = "0";
        frameSlider.max = "0";
        frameSlider.value = "0";
        frameSlider.style.cssText = "flex:1;cursor:pointer;";
        const frameLabel = document.createElement("span");
        frameLabel.textContent = "Frame —";
        frameLabel.style.cssText = "min-width:86px;text-align:right;font-family:monospace;color:#86efac;font-size:10px;";
        bar.append(playBtn, frameSlider, frameLabel);

        // Live Fit Control Panel (two-way synced to ComfyUI node widgets!)
        const ctrlPanel = document.createElement("div");
        ctrlPanel.style.cssText =
          "display:flex;flex-direction:column;gap:4px;padding:6px;background:#141923;border:1px solid #222c3d;border-radius:6px;";

        const getWidget = (name) => (node.widgets || []).find((w) => w.name === name);
        const setWidgetVal = (name, val) => {
          const w = getWidget(name);
          if (w) {
            w.value = val;
            node.setDirtyCanvas?.(true, true);
          }
        };

        let overlayOpacity = 0.65;
        let state = {
          focal_scale: 1.0,
          z_offset: 0.0,
          tx_offset_px: 0.0,
          ty_offset_px: 0.0,
          rot_x_deg: 0.0,
          rot_y_deg: 0.0,
          rot_z_deg: 0.0,
        };

        const sliderRefs = {};
        const makeSliderRow = (labelTxt, key, min, max, step, initial, fmt, isWidget = true) => {
          const row = document.createElement("div");
          row.style.cssText = "display:grid;grid-template-columns:72px 1fr 48px;gap:6px;align-items:center;";
          const lbl = document.createElement("span");
          lbl.textContent = labelTxt;
          lbl.style.cssText = "font-family:monospace;font-size:10px;color:#cbd5e1;";
          const inp = document.createElement("input");
          inp.type = "range";
          inp.min = String(min);
          inp.max = String(max);
          inp.step = String(step);
          inp.value = String(initial);
          inp.style.cssText = "width:100%;cursor:pointer;";
          const valLbl = document.createElement("span");
          valLbl.textContent = fmt(initial);
          valLbl.style.cssText = "font-family:monospace;font-size:10px;color:#38bdf8;text-align:right;";

          inp.oninput = () => {
            const v = parseFloat(inp.value);
            valLbl.textContent = fmt(v);
            if (isWidget) {
              state[key] = v;
              setWidgetVal(key, v);
            } else {
              overlayOpacity = v;
            }
            scheduleRender();
          };
          row.append(lbl, inp, valLbl);
          ctrlPanel.appendChild(row);
          sliderRefs[key] = { inp, valLbl, fmt };
        };

        makeSliderRow("Opacity", "opacity", 0.0, 1.0, 0.02, overlayOpacity, (v) => `${Math.round(v * 100)}%`, false);
        makeSliderRow("Focal", "focal_scale", 0.4, 2.5, 0.01, 1.0, (v) => v.toFixed(2), true);
        makeSliderRow("Z Offset", "z_offset", -0.5, 0.5, 0.005, 0.0, (v) => v.toFixed(3), true);
        makeSliderRow("TX (px)", "tx_offset_px", -150, 150, 0.5, 0.0, (v) => v.toFixed(1), true);
        makeSliderRow("TY (px)", "ty_offset_px", -150, 150, 0.5, 0.0, (v) => v.toFixed(1), true);
        makeSliderRow("Pitch X", "rot_x_deg", -45, 45, 0.5, 0.0, (v) => `${v.toFixed(1)}°`, true);
        makeSliderRow("Yaw Y", "rot_y_deg", -45, 45, 0.5, 0.0, (v) => `${v.toFixed(1)}°`, true);
        makeSliderRow("Roll Z", "rot_z_deg", -45, 45, 0.5, 0.0, (v) => `${v.toFixed(1)}°`, true);

        const bottomRow = document.createElement("div");
        bottomRow.style.cssText = "display:flex;align-items:center;justify-content:space-between;margin-top:2px;";
        const tip = document.createElement("span");
        tip.textContent = "Drag = TX/TY · Shift+Drag = Rotate · Wheel = Focal";
        tip.style.cssText = "font-size:9px;color:#64748b;";
        const resetBtn = document.createElement("button");
        resetBtn.textContent = "Reset Fit";
        resetBtn.style.cssText =
          "background:#334155;color:#e2e8f0;border:none;border-radius:4px;padding:2px 8px;cursor:pointer;font-size:10px;";
        resetBtn.onclick = () => {
          const defs = { focal_scale: 1.0, z_offset: 0.0, tx_offset_px: 0.0, ty_offset_px: 0.0, rot_x_deg: 0.0, rot_y_deg: 0.0, rot_z_deg: 0.0 };
          for (const [k, v] of Object.entries(defs)) {
            state[k] = v;
            setWidgetVal(k, v);
            if (sliderRefs[k]) {
              sliderRefs[k].inp.value = String(v);
              sliderRefs[k].valLbl.textContent = sliderRefs[k].fmt(v);
            }
          }
          scheduleRender();
        };
        bottomRow.append(tip, resetBtn);
        ctrlPanel.appendChild(bottomRow);

        wrap.append(header, stage, bar, ctrlPanel);

        // Live Fit data cache
        let lfMeta = null;
        let faces = null; // Int32Array
        let frameCache = new Map(); // idx -> { img, verts, lm }
        let scrubberFrames = [];
        let fps = 24;
        let idx = 0;
        let timer = null;
        let rafPending = false;
        let loadToken = 0;

        // Interactive canvas drag -> TX/TY, wheel -> focal_scale
        let dragging = false;
        let dragX = 0;
        let dragY = 0;
        canvas.addEventListener("pointerdown", (e) => {
          if (!lfMeta?.enabled) return;
          dragging = true;
          dragX = e.clientX;
          dragY = e.clientY;
          canvas.style.cursor = "grabbing";
          canvas.setPointerCapture?.(e.pointerId);
        });
        canvas.addEventListener("pointermove", (e) => {
          if (!dragging) return;
          const rect = canvas.getBoundingClientRect();
          const sx = canvas.width / Math.max(1, rect.width);
          const sy = canvas.height / Math.max(1, rect.height);
          const dx = (e.clientX - dragX) * sx;
          const dy = (e.clientY - dragY) * sy;
          dragX = e.clientX;
          dragY = e.clientY;
          if (e.shiftKey) {
            state.rot_y_deg = Math.max(-45, Math.min(45, Math.round((state.rot_y_deg + dx * 0.22) * 2) / 2));
            state.rot_x_deg = Math.max(-45, Math.min(45, Math.round((state.rot_x_deg + dy * 0.22) * 2) / 2));
            setWidgetVal("rot_y_deg", state.rot_y_deg);
            setWidgetVal("rot_x_deg", state.rot_x_deg);
            if (sliderRefs.rot_y_deg) {
              sliderRefs.rot_y_deg.inp.value = String(state.rot_y_deg);
              sliderRefs.rot_y_deg.valLbl.textContent = sliderRefs.rot_y_deg.fmt(state.rot_y_deg);
            }
            if (sliderRefs.rot_x_deg) {
              sliderRefs.rot_x_deg.inp.value = String(state.rot_x_deg);
              sliderRefs.rot_x_deg.valLbl.textContent = sliderRefs.rot_x_deg.fmt(state.rot_x_deg);
            }
          } else {
            state.tx_offset_px = Math.max(-300, Math.min(300, state.tx_offset_px + dx));
            state.ty_offset_px = Math.max(-300, Math.min(300, state.ty_offset_px + dy));
            setWidgetVal("tx_offset_px", Math.round(state.tx_offset_px * 2) / 2);
            setWidgetVal("ty_offset_px", Math.round(state.ty_offset_px * 2) / 2);
            if (sliderRefs.tx_offset_px) {
              sliderRefs.tx_offset_px.inp.value = String(state.tx_offset_px);
              sliderRefs.tx_offset_px.valLbl.textContent = sliderRefs.tx_offset_px.fmt(state.tx_offset_px);
            }
            if (sliderRefs.ty_offset_px) {
              sliderRefs.ty_offset_px.inp.value = String(state.ty_offset_px);
              sliderRefs.ty_offset_px.valLbl.textContent = sliderRefs.ty_offset_px.fmt(state.ty_offset_px);
            }
          }
          scheduleRender();
        });
        const stopDrag = () => {
          dragging = false;
          canvas.style.cursor = "grab";
        };
        canvas.addEventListener("pointerup", stopDrag);
        canvas.addEventListener("pointercancel", stopDrag);
        canvas.addEventListener(
          "wheel",
          (e) => {
            if (!lfMeta?.enabled) return;
            e.preventDefault();
            const delta = e.deltaY < 0 ? 0.015 : -0.015;
            state.focal_scale = Math.max(0.4, Math.min(2.5, state.focal_scale + delta));
            const rounded = Math.round(state.focal_scale * 100) / 100;
            state.focal_scale = rounded;
            setWidgetVal("focal_scale", rounded);
            if (sliderRefs.focal_scale) {
              sliderRefs.focal_scale.inp.value = String(rounded);
              sliderRefs.focal_scale.valLbl.textContent = sliderRefs.focal_scale.fmt(rounded);
            }
            scheduleRender();
          },
          { passive: false }
        );

        const syncFromWidgets = () => {
          for (const k of ["focal_scale", "z_offset", "tx_offset_px", "ty_offset_px", "rot_x_deg", "rot_y_deg", "rot_z_deg"]) {
            const w = getWidget(k);
            if (w && typeof w.value === "number" && Number.isFinite(w.value)) {
              state[k] = w.value;
              if (sliderRefs[k]) {
                sliderRefs[k].inp.value = String(w.value);
                sliderRefs[k].valLbl.textContent = sliderRefs[k].fmt(w.value);
              }
            }
          }
        };

        const fetchFrameAsset = async (i) => {
          if (frameCache.has(i)) return frameCache.get(i);
          if (!lfMeta?.frames?.[i]) return null;
          const meta = lfMeta.frames[i];
          const tok = loadToken;
          const q = `&t=${tok}`;

          const imgPromise = new Promise((resolve) => {
            const im = new Image();
            im.onload = () => resolve(im);
            im.onerror = () => resolve(null);
            im.src = `/gnm_pro/livefit?file=${encodeURIComponent(meta.plate)}${q}`;
          });
          const vertsPromise = fetch(`/gnm_pro/livefit?file=${encodeURIComponent(meta.verts)}${q}`)
            .then((r) => (r.ok ? r.arrayBuffer() : null))
            .then((buf) => (buf ? new Float32Array(buf) : null));
          const lmPromise = fetch(`/gnm_pro/livefit?file=${encodeURIComponent(meta.lm)}${q}`)
            .then((r) => (r.ok ? r.arrayBuffer() : null))
            .then((buf) => (buf ? new Float32Array(buf) : null));

          const [img, verts, lm] = await Promise.all([imgPromise, vertsPromise, lmPromise]);
          const entry = { img, verts, lm, meta };
          if (tok === loadToken) frameCache.set(i, entry);
          return entry;
        };

        // Pre-allocated projection buffers for 60 FPS rendering
        let projU = new Float32Array(0);
        let projV = new Float32Array(0);
        let projZ = new Float32Array(0);
        let triOrder = [];

        const renderLive = () => {
          rafPending = false;
          if (!lfMeta?.enabled) return;
          const entry = frameCache.get(idx);
          if (!entry) {
            fetchFrameAsset(idx).then(() => scheduleRender());
            return;
          }
          const { img, verts, lm, meta } = entry;
          const w = meta.w || 512;
          const h = meta.h || 512;
          if (canvas.width !== w || canvas.height !== h) {
            canvas.width = w;
            canvas.height = h;
          }

          ctx.clearRect(0, 0, w, h);
          if (img) ctx.drawImage(img, 0, 0, w, h);
          if (viewMode === "plate" || overlayOpacity <= 0.005 || !verts) return;

          const nVerts = Math.floor(verts.length / 3);
          if (projU.length < nVerts) {
            projU = new Float32Array(nVerts);
            projV = new Float32Array(nVerts);
            projZ = new Float32Array(nVerts);
          }

          const kb = meta.k_base;
          const fx = kb[0] * state.focal_scale;
          const fy = kb[1] * state.focal_scale;
          const cx = kb[2] + state.tx_offset_px;
          const cy = kb[3] + state.ty_offset_px;
          const dz = state.z_offset;
          const piv = meta.pivot || [0, 0, 0];
          const px0 = piv[0], py0 = piv[1], pz0 = piv[2];
          const ax = (state.rot_x_deg || 0) * Math.PI / 180;
          const ay = (state.rot_y_deg || 0) * Math.PI / 180;
          const az = (state.rot_z_deg || 0) * Math.PI / 180;
          const cxr = Math.cos(ax), sxr = Math.sin(ax);
          const cyr = Math.cos(ay), syr = Math.sin(ay);
          const czr = Math.cos(az), szr = Math.sin(az);
          // R = Rz @ Ry @ Rx matching Python _euler_matrix_xyz exactly
          const r00 = czr * cyr;
          const r01 = czr * syr * sxr - szr * cxr;
          const r02 = czr * syr * cxr + szr * sxr;
          const r10 = szr * cyr;
          const r11 = szr * syr * sxr + czr * cxr;
          const r12 = szr * syr * cxr - czr * sxr;
          const r20 = -syr;
          const r21 = cyr * sxr;
          const r22 = cyr * cxr;
          const doRot = Math.abs(ax) > 1e-5 || Math.abs(ay) > 1e-5 || Math.abs(az) > 1e-5;

          for (let i = 0; i < nVerts; i++) {
            const j = i * 3;
            let vx = verts[j];
            let vy = verts[j + 1];
            let vz = verts[j + 2];
            if (doRot) {
              const lx = vx - px0, ly = vy - py0, lz = vz - pz0;
              vx = r00 * lx + r01 * ly + r02 * lz + px0;
              vy = r10 * lx + r11 * ly + r12 * lz + py0;
              vz = r20 * lx + r21 * ly + r22 * lz + pz0;
            }
            vz += dz;
            const zs = Math.abs(vz) < 1e-5 ? 1e-5 : vz;
            projU[i] = fx * (vx / zs) + cx;
            projV[i] = fy * (vy / zs) + cy;
            projZ[i] = vz;
          }

          ctx.save();
          if (viewMode === "dots") {
            // Subtle blue silhouette points + crisp green GLR landmarks
            ctx.globalAlpha = overlayOpacity * 0.7;
            ctx.fillStyle = "#38bdf8";
            for (let i = 0; i < nVerts; i += 4) {
              const u = projU[i], v = projV[i];
              if (u >= 0 && u < w && v >= 0 && v < h) ctx.fillRect(u - 1, v - 1, 2, 2);
            }
            if (lm && lm.length >= 2) {
              ctx.globalAlpha = Math.min(1, overlayOpacity + 0.2);
              ctx.fillStyle = "#22c55e";
              for (let i = 0; i < lm.length; i += 2) {
                const lx = lm[i], ly = lm[i + 1];
                ctx.fillRect(lx - 1.5, ly - 1.5, 3, 3);
              }
            }
            ctx.restore();
            return;
          }

          if (!faces || faces.length < 3) {
            ctx.restore();
            return;
          }

          const nFaces = Math.floor(faces.length / 3);
          if (viewMode === "wire") {
            ctx.globalAlpha = overlayOpacity;
            ctx.strokeStyle = "#38bdf8";
            ctx.lineWidth = 0.7;
            ctx.beginPath();
            // Draw every triangle edge cleanly (stride 2 if super dense mesh for instant 60 FPS)
            const step = nFaces > 16000 ? 2 : 1;
            // Auto-detect front-facing winding sign (front triangles have smaller average Z!)
            let zPosSum = 0, zPosCnt = 0, zNegSum = 0, zNegCnt = 0;
            for (let f = 0; f < nFaces; f += Math.max(1, Math.floor(nFaces / 400))) {
              const fi = f * 3;
              const a = faces[fi], b = faces[fi + 1], c = faces[fi + 2];
              const zm = (projZ[a] + projZ[b] + projZ[c]) * 0.333333;
              if (zm <= 0.01) continue;
              const cr = (projU[b] - projU[a]) * (projV[c] - projV[a]) - (projV[b] - projV[a]) * (projU[c] - projU[a]);
              if (cr > 0) { zPosSum += zm; zPosCnt++; }
              else if (cr < 0) { zNegSum += zm; zNegCnt++; }
            }
            const wantPos = zPosCnt > 0 && zNegCnt > 0 ? (zPosSum / zPosCnt) < (zNegSum / zNegCnt) : true;

            for (let f = 0; f < nFaces; f += step) {
              const fi = f * 3;
              const a = faces[fi], b = faces[fi + 1], c = faces[fi + 2];
              if (projZ[a] <= 0.01 || projZ[b] <= 0.01 || projZ[c] <= 0.01) continue;
              const ax = projU[a], ay = projV[a];
              const bx = projU[b], by = projV[b];
              const cxp = projU[c], cyp = projV[c];
              const cross = (bx - ax) * (cyp - ay) - (by - ay) * (cxp - ax);
              if (wantPos ? cross <= 0 : cross >= 0) continue;
              ctx.moveTo(ax, ay);
              ctx.lineTo(bx, by);
              ctx.lineTo(cxp, cyp);
              ctx.lineTo(ax, ay);
            }
            ctx.stroke();
            ctx.restore();
            return;
          }

          // Solid Blue Mode: auto-detect front-facing winding + painter's depth sort (fixes inside-out skull!)
          let zPosSum = 0, zPosCnt = 0, zNegSum = 0, zNegCnt = 0;
          for (let f = 0; f < nFaces; f += Math.max(1, Math.floor(nFaces / 400))) {
            const fi = f * 3;
            const a = faces[fi], b = faces[fi + 1], c = faces[fi + 2];
            const zm = (projZ[a] + projZ[b] + projZ[c]) * 0.333333;
            if (zm <= 0.01) continue;
            const cr = (projU[b] - projU[a]) * (projV[c] - projV[a]) - (projV[b] - projV[a]) * (projU[c] - projU[a]);
            if (cr > 0) { zPosSum += zm; zPosCnt++; }
            else if (cr < 0) { zNegSum += zm; zNegCnt++; }
          }
          const wantPos = zPosCnt > 0 && zNegCnt > 0 ? (zPosSum / zPosCnt) < (zNegSum / zNegCnt) : true;

          triOrder.length = 0;
          for (let f = 0; f < nFaces; f++) {
            const fi = f * 3;
            const a = faces[fi], b = faces[fi + 1], c = faces[fi + 2];
            const za = projZ[a], zb = projZ[b], zc = projZ[c];
            if (za <= 0.01 || zb <= 0.01 || zc <= 0.01) continue;
            const ax = projU[a], ay = projV[a];
            const bx = projU[b], by = projV[b];
            const cxp = projU[c], cyp = projV[c];
            const cross = (bx - ax) * (cyp - ay) - (by - ay) * (cxp - ax);
            if (wantPos ? cross <= 0 : cross >= 0) continue;
            triOrder.push({ f, z: (za + zb + zc) * 0.333333 });
          }
          triOrder.sort((p, q) => q.z - p.z);

          ctx.globalAlpha = overlayOpacity;
          const lx = 0.25, ly = -0.35, lz = -0.90;
          const ln = Math.hypot(lx, ly, lz);
          const lnx = lx / ln, lny = ly / ln, lnz = lz / ln;

          for (let k = 0; k < triOrder.length; k++) {
            const fi = triOrder[k].f * 3;
            const a = faces[fi], b = faces[fi + 1], c = faces[fi + 2];
            const a3 = a * 3, b3 = b * 3, c3 = c * 3;
            const e1x = verts[b3] - verts[a3];
            const e1y = verts[b3 + 1] - verts[a3 + 1];
            const e1z = verts[b3 + 2] - verts[a3 + 2];
            const e2x = verts[c3] - verts[a3];
            const e2y = verts[c3 + 1] - verts[a3 + 1];
            const e2z = verts[c3 + 2] - verts[a3 + 2];
            const nx = e1y * e2z - e1z * e2y;
            const ny = e1z * e2x - e1x * e2z;
            const nz = e1x * e2y - e1y * e2x;
            const nn = Math.hypot(nx, ny, nz) || 1;
            const ndl = Math.max(0, Math.min(1, Math.abs((nx * lnx + ny * lny + nz * lnz) / nn)));
            const lit = 0.28 + 0.72 * ndl;
            const r = Math.round(45 * lit);
            const g = Math.round(135 * lit);
            const bl = Math.round(238 * lit);
            ctx.fillStyle = `rgb(${r},${g},${bl})`;
            ctx.beginPath();
            ctx.moveTo(projU[a], projV[a]);
            ctx.lineTo(projU[b], projV[b]);
            ctx.lineTo(projU[c], projV[c]);
            ctx.closePath();
            ctx.fill();
          }
          ctx.restore();
        };

        const scheduleRender = () => {
          if (rafPending) return;
          rafPending = true;
          requestAnimationFrame(renderLive);
        };

        const showFrame = (i) => {
          const total = lfMeta?.enabled ? lfMeta.frames.length : scrubberFrames.length;
          if (!total) return;
          idx = ((i % total) + total) % total;
          frameSlider.value = String(idx);
          if (lfMeta?.enabled) {
            const f = lfMeta.frames[idx];
            frameLabel.textContent = `F${f.frame} (${idx + 1}/${total})`;
            scheduleRender();
          } else {
            const f = scrubberFrames[idx];
            fallbackImg.src = `/view?filename=${encodeURIComponent(f.filename)}&subfolder=${encodeURIComponent(f.subfolder)}&type=${encodeURIComponent(f.type)}&t=${Date.now()}`;
            frameLabel.textContent = `F${f.frame} (${idx + 1}/${total})`;
          }
        };

        const stop = () => {
          if (timer) {
            clearInterval(timer);
            timer = null;
          }
          playBtn.textContent = "Play";
        };

        playBtn.onclick = () => {
          const total = lfMeta?.enabled ? lfMeta.frames.length : scrubberFrames.length;
          if (!total) return;
          if (timer) stop();
          else {
            playBtn.textContent = "Pause";
            timer = setInterval(() => showFrame(idx + 1), Math.max(20, Math.round(1000 / Math.max(1, fps))));
          }
        };
        frameSlider.oninput = () => {
          stop();
          showFrame(parseInt(frameSlider.value, 10) || 0);
        };

        // Keep live canvas synced if user drags native ComfyUI widgets directly
        const origCallbackHook = () => {
          for (const k of ["focal_scale", "z_offset", "tx_offset_px", "ty_offset_px", "rot_x_deg", "rot_y_deg", "rot_z_deg"]) {
            const w = getWidget(k);
            if (!w || w._gnmLiveHooked) continue;
            w._gnmLiveHooked = true;
            const prev = w.callback;
            w.callback = function (...args) {
              const r = prev?.apply(this, args);
              if (lfMeta?.enabled) {
                syncFromWidgets();
                scheduleRender();
              }
              return r;
            };
          }
        };
        setTimeout(origCallbackHook, 250);

        this._gnmLoadScrubber = (payload) => {
          stop();
          scrubberFrames = payload?.frames || [];
          fps = payload?.fps || 24;
          if (!lfMeta?.enabled) {
            frameSlider.max = String(Math.max(0, scrubberFrames.length - 1));
            if (scrubberFrames.length) {
              canvas.style.display = "none";
              fallbackImg.style.display = "block";
              hint.textContent = "Scrubber preview loaded";
              showFrame(0);
            } else {
              frameLabel.textContent = "Single mode";
            }
          }
        };

        this._gnmLoadLiveFit = async (payload) => {
          stop();
          if (!payload?.enabled || !payload?.frames?.length) {
            lfMeta = null;
            return;
          }
          loadToken = Date.now();
          lfMeta = payload;
          frameCache = new Map();
          fps = payload.fps || 24;

          if (payload.initial) {
            for (const k of ["focal_scale", "z_offset", "tx_offset_px", "ty_offset_px", "rot_x_deg", "rot_y_deg", "rot_z_deg"]) {
              if (typeof payload.initial[k] === "number") {
                state[k] = payload.initial[k];
                if (sliderRefs[k]) {
                  sliderRefs[k].inp.value = String(state[k]);
                  sliderRefs[k].valLbl.textContent = sliderRefs[k].fmt(state[k]);
                }
              }
            }
          }
          origCallbackHook();

          canvas.style.display = "block";
          fallbackImg.style.display = "none";
          hint.textContent = "Loading 3D mesh for 60 FPS Live Fit...";

          const fBuf = await fetch(`/gnm_pro/livefit?file=${encodeURIComponent(payload.faces)}&t=${loadToken}`).then((r) =>
            r.ok ? r.arrayBuffer() : null
          );
          faces = fBuf ? new Int32Array(fBuf) : null;

          frameSlider.max = String(Math.max(0, payload.frames.length - 1));
          const startIdx = Math.min(Math.max(0, payload.active_idx || 0), payload.frames.length - 1);
          await fetchFrameAsset(startIdx);
          hint.style.display = "none";
          showFrame(startIdx);
        };

        this.addDOMWidget("gnm_v5_livefit", "custom", wrap, { serialize: false });
      };
      const origExec = nodeType.prototype.onExecuted;
      nodeType.prototype.onExecuted = function (msg) {
        origExec?.apply(this, arguments);
        const lf = msg?.gnm_livefit?.[0];
        if (lf?.enabled) this._gnmLoadLiveFit?.(lf);
        const sc = msg?.gnm_scrubber?.[0];
        if (sc) this._gnmLoadScrubber?.(sc);
      };
      return;
    }

    // 4. Interactive 68-Channel OpenXR Expression Editor & REAL 3D Orbit Viewport
    if (nodeData.name === "GNMExpressionEditor") {
      const origCreate = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        origCreate?.apply(this, arguments);

        // Shrink oversized empty overrides_json multiline box so the 3D viewport gets maximum room
        const ovWidget = (this.widgets || []).find((w) => w.name === "overrides_json");
        if (ovWidget) {
          ovWidget.computeSize = () => [280, 56];
          if (ovWidget.inputEl) {
            ovWidget.inputEl.style.height = "48px";
            ovWidget.inputEl.style.minHeight = "44px";
            ovWidget.inputEl.style.maxHeight = "64px";
            ovWidget.inputEl.style.fontSize = "10px";
          }
        }

        const root = document.createElement("div");
        root.style.cssText =
          "display:flex;flex-direction:column;gap:6px;padding:6px;background:#0f131a;border:1px solid #223044;border-radius:8px;color:#e5e7eb;font-family:sans-serif;font-size:11px;width:100%;box-sizing:border-box;";

        // --- REAL Interactive HTML5 <canvas> 3D Orbit Viewport ---
        const vpWrap = document.createElement("div");
        vpWrap.style.cssText =
          "position:relative;width:100%;min-height:260px;height:260px;background:radial-gradient(circle at 50% 40%, #141b28 0%, #070a0f 100%);border:1px solid #1f3344;border-radius:6px;overflow:hidden;user-select:none;touch-action:none;cursor:grab;";

        const vpCanvas = document.createElement("canvas");
        vpCanvas.style.cssText = "width:100%;height:100%;display:block;";
        vpWrap.appendChild(vpCanvas);

        const vpHint = document.createElement("div");
        vpHint.style.cssText =
          "position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-size:11px;color:#7f96ad;text-align:center;padding:12px;pointer-events:none;";
        vpHint.textContent = "Run Node 4b to load Live 3D Orbit Mesh (drag to orbit, scroll to zoom).";
        vpWrap.appendChild(vpHint);

        const vpBadge = document.createElement("div");
        vpBadge.style.cssText =
          "position:absolute;top:6px;left:6px;background:rgba(10,14,20,0.82);border:1px solid rgba(66,212,244,0.35);color:#7ae6ff;font-family:monospace;font-size:10px;padding:2px 6px;border-radius:4px;pointer-events:none;display:none;";
        vpWrap.appendChild(vpBadge);

        const vpHud = document.createElement("div");
        vpHud.style.cssText =
          "position:absolute;bottom:6px;left:6px;right:6px;display:flex;gap:4px;flex-wrap:wrap;pointer-events:none;justify-content:space-between;align-items:flex-end;";
        const vpGainTags = document.createElement("div");
        vpGainTags.style.cssText = "display:flex;gap:3px;flex-wrap:wrap;";
        const vpOrbTip = document.createElement("div");
        vpOrbTip.style.cssText =
          "font-family:monospace;font-size:9px;color:rgba(191,234,255,0.65);background:rgba(7,10,15,0.65);padding:1px 5px;border-radius:3px;";
        vpOrbTip.textContent = "Drag: Orbit · Wheel: Zoom · Sliders = Approx Preview";
        vpHud.append(vpGainTags, vpOrbTip);
        vpWrap.appendChild(vpHud);

        const vpToolbar = document.createElement("div");
        vpToolbar.style.cssText = "position:absolute;top:6px;right:6px;display:flex;gap:4px;";
        const btnStyle = (active) =>
          `border:1px solid ${active ? "#42d4f4" : "#2b4257"};background:${active ? "#123447" : "rgba(10,14,20,0.82)"};color:${active ? "#9beeff" : "#cbd5e1"};border-radius:4px;padding:2px 7px;cursor:pointer;font-size:10px;font-weight:600;`;
        const solidBtn = document.createElement("button");
        solidBtn.textContent = "Solid";
        solidBtn.style.cssText = btnStyle(true);
        const wireBtn = document.createElement("button");
        wireBtn.textContent = "Wire";
        wireBtn.style.cssText = btnStyle(false);
        const rstOrbBtn = document.createElement("button");
        rstOrbBtn.textContent = "Reset";
        rstOrbBtn.style.cssText = btnStyle(false);
        vpToolbar.append(solidBtn, wireBtn, rstOrbBtn);
        vpWrap.appendChild(vpToolbar);

        // Playback bar
        const vpCtrl = document.createElement("div");
        vpCtrl.style.cssText = "display:flex;align-items:center;gap:6px;";
        const vpPlay = document.createElement("button");
        vpPlay.textContent = "▶ Play";
        vpPlay.style.cssText =
          "background:#162432;color:#e5f4ff;border:1px solid #2b4c66;border-radius:4px;padding:2px 8px;cursor:pointer;font-size:10px;font-weight:600;min-width:52px;";
        const vpScrub = document.createElement("input");
        vpScrub.type = "range";
        vpScrub.min = "0";
        vpScrub.max = "0";
        vpScrub.value = "0";
        vpScrub.style.cssText = "flex:1;accent-color:#42d4f4;";
        const vpFrameLbl = document.createElement("span");
        vpFrameLbl.textContent = "F—";
        vpFrameLbl.style.cssText = "font-family:monospace;font-size:10px;color:#93c5fd;min-width:38px;text-align:right;";
        vpCtrl.append(vpPlay, vpScrub, vpFrameLbl);

        // Search & region pills
        const top = document.createElement("div");
        top.style.cssText = "display:flex;gap:6px;align-items:center;";
        const search = document.createElement("input");
        search.type = "text";
        search.placeholder = "Search 68 channels (jaw, tongue, blink...)";
        search.style.cssText =
          "flex:1;background:#0b0e14;color:#e5e7eb;border:1px solid #2b3547;border-radius:4px;padding:4px 6px;font-size:11px;";
        const resetBtn = document.createElement("button");
        resetBtn.textContent = "Reset All";
        resetBtn.style.cssText =
          "background:#374151;color:#fff;border:none;border-radius:4px;padding:4px 8px;cursor:pointer;font-size:10px;";
        top.append(search, resetBtn);

        const regionsRow = document.createElement("div");
        regionsRow.style.cssText = "display:flex;flex-wrap:wrap;gap:4px;";
        const regions = ["all", "brows", "eyes", "jaw", "mouth", "cheeks", "nose", "tongue"];
        let activeRegion = "all";

        const peakBanner = document.createElement("div");
        peakBanner.style.cssText = "font-family:monospace;font-size:10px;color:#93c5fd;";
        peakBanner.textContent = "Run node to inspect 68 OpenXR blendshapes & live 3D mesh.";

        const list = document.createElement("div");
        list.style.cssText =
          "max-height:175px;overflow-y:auto;display:flex;flex-direction:column;gap:4px;padding-right:3px;";

        // --- 3D Orbit State ---
        let orbitData = null;        // { faces: Int32Array, fcols: Uint8Array, vertFiles: [], numVerts, numFaces, startFrame, fps, stamp }
        const vertCache = new Map(); // idx -> Float32Array
        let curFrameIdx = 0;
        let curVerts = null;
        let yaw = 0.0;
        let pitch = 0.0;
        let zoom = 1.0;
        let renderMode = "solid";    // "solid" | "wire"
        let isDragging = false;
        let lastX = 0, lastY = 0;
        let exprTimer = null;
        let selectedChannel = "";
        let channels = [];

        const readGainMap = () => {
          const out = {};
          const keys = ["brows", "eyes", "jaw", "mouth", "cheeks", "nose", "tongue"];
          for (const k of keys) {
            const w = (this.widgets || []).find((ww) => ww.name === `${k}_gain`);
            out[k] = w ? parseFloat(w.value ?? 1.0) : 1.0;
          }
          return out;
        };

        const updateGainHud = () => {
          const gm = readGainMap();
          vpGainTags.innerHTML = "";
          let activeTint = null;
          let maxDelta = 0;
          for (const [k, v] of Object.entries(gm)) {
            const d = Math.abs(v - 1.0);
            if (d > 0.01) {
              const pill = document.createElement("span");
              pill.textContent = `${k} ${v.toFixed(2)}×`;
              pill.style.cssText =
                `font-family:monospace;font-size:9px;padding:1px 5px;border-radius:3px;background:${v > 1 ? "rgba(66,212,244,0.22)" : "rgba(245,158,11,0.22)"};border:1px solid ${v > 1 ? "rgba(66,212,244,0.65)" : "rgba(245,158,11,0.65)"};color:${v > 1 ? "#a5f3fc" : "#fde68a"};`;
              vpGainTags.appendChild(pill);
              if (d > maxDelta) { maxDelta = d; activeTint = v > 1 ? "rgba(66,212,244,0.18)" : "rgba(245,158,11,0.18)"; }
            }
          }
          vpWrap.style.borderColor = activeTint ? (maxDelta > 0.01 ? "#42d4f4" : "#1f3344") : "#1f3344";
        };

        const computeRegionDeltas = () => {
          const gm = readGainMap();
          const ov = readOverrides();
          const delta = { brows: 0, eyes: 0, jaw: 0, mouth: 0, cheeks: 0, nose: 0, tongue: 0 };
          const count = { brows: 0, eyes: 0, jaw: 0, mouth: 0, cheeks: 0, nose: 0, tongue: 0 };
          for (const k of Object.keys(delta)) delta[k] = (gm[k] ?? 1.0) - 1.0;
          if (channels && channels.length) {
            for (const ch of channels) {
              const m = typeof ov[ch.name] === "number" ? ov[ch.name] : 1.0;
              if (Math.abs(m - 1.0) > 1e-4 && ch.region in delta) {
                delta[ch.region] += (m - 1.0) * Math.max(0.25, ch.peak || 0.4);
                count[ch.region] += 1;
              }
            }
          }
          // Clamp for tasteful, readable preview motion
          for (const k of Object.keys(delta)) {
            if (count[k] > 1) delta[k] = (gm[k] - 1.0) + (delta[k] - (gm[k] - 1.0)) / Math.sqrt(count[k]);
            delta[k] = Math.max(-1.2, Math.min(1.5, delta[k]));
          }
          return delta;
        };

        let _lastGainSig = "";
        const render3D = () => {
          const rect = vpWrap.getBoundingClientRect();
          const W = Math.max(240, Math.round(rect.width || 360));
          const H = Math.max(200, Math.round(rect.height || 260));
          const dpr = Math.min(window.devicePixelRatio || 1, 2);
          if (vpCanvas.width !== Math.round(W * dpr) || vpCanvas.height !== Math.round(H * dpr)) {
            vpCanvas.width = Math.round(W * dpr);
            vpCanvas.height = Math.round(H * dpr);
          }
          const ctx = vpCanvas.getContext("2d");
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.clearRect(0, 0, W, H);

          if (!orbitData || !orbitData.faces || !curVerts) {
            return;
          }
          const verts = curVerts;
          const faces = orbitData.faces;
          const fcols = orbitData.fcols;
          const nv = orbitData.numVerts;
          const nf = orbitData.numFaces;

          // Center mesh on its bounding box centroid
          let minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9, minZ = 1e9, maxZ = -1e9;
          for (let i = 0; i < nv; i++) {
            const x = verts[i * 3], y = verts[i * 3 + 1], z = verts[i * 3 + 2];
            if (x < minX) minX = x; if (x > maxX) maxX = x;
            if (y < minY) minY = y; if (y > maxY) maxY = y;
            if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
          }
          const cx = (minX + maxX) * 0.5;
          const cy = (minY + maxY) * 0.5;
          const cz = (minZ + maxZ) * 0.5;
          const span = Math.max(1e-4, Math.max(maxX - minX, maxY - minY, maxZ - minZ));
          const scale = (Math.min(W, H) * 0.78 / span) * zoom;

          const cosY = Math.cos(yaw), sinY = Math.sin(yaw);
          const cosP = Math.cos(pitch), sinP = Math.sin(pitch);

          const rDelta = computeRegionDeltas();
          const hasAnyDelta = Object.values(rDelta).some((v) => Math.abs(v) > 0.01);
          const hSpan = Math.max(1e-4, maxY - minY);
          const wSpan = Math.max(1e-4, maxX - minX);
          const dSpan = Math.max(1e-4, maxZ - minZ);
          const vTint = hasAnyDelta ? new Float32Array(nv) : null;

          const rx = new Float32Array(nv);
          const ry = new Float32Array(nv);
          const rz = new Float32Array(nv);
          const sx = new Float32Array(nv);
          const sy = new Float32Array(nv);
          const camDist = span * 2.8;

          for (let i = 0; i < nv; i++) {
            let x0 = verts[i * 3] - cx;
            let y0 = verts[i * 3 + 1] - cy;
            let z0 = verts[i * 3 + 2] - cz;

            if (hasAnyDelta) {
              // Normalized coords on centered head (-0.5..+0.5; +Y = down, -Z = front face)
              const nx0 = x0 / wSpan;
              const ny0 = y0 / hSpan;
              const nz0 = z0 / dSpan;
              const frontMask = Math.max(0, Math.min(1, (-nz0 + 0.12) * 2.2));
              if (frontMask > 0.01) {
                let dSum = 0;
                // Brows (upper face)
                const wBrow = Math.exp(-Math.pow((ny0 + 0.19) / 0.08, 2)) * Math.exp(-Math.pow(nx0 / 0.28, 2)) * frontMask;
                if (Math.abs(rDelta.brows) > 0.01 && wBrow > 0.05) {
                  y0 -= rDelta.brows * hSpan * 0.030 * wBrow;
                  dSum += rDelta.brows * wBrow;
                }
                // Eyes
                const wEye = Math.exp(-Math.pow((ny0 + 0.10) / 0.06, 2)) * Math.exp(-Math.pow((Math.abs(nx0) - 0.13) / 0.09, 2)) * frontMask;
                if (Math.abs(rDelta.eyes) > 0.01 && wEye > 0.05) {
                  z0 -= rDelta.eyes * dSpan * 0.025 * wEye;
                  dSum += rDelta.eyes * wEye;
                }
                // Nose
                const wNose = Math.exp(-Math.pow((ny0 - 0.01) / 0.075, 2)) * Math.exp(-Math.pow(nx0 / 0.10, 2)) * frontMask;
                if (Math.abs(rDelta.nose) > 0.01 && wNose > 0.05) {
                  x0 *= (1.0 + rDelta.nose * 0.045 * wNose);
                  y0 -= rDelta.nose * hSpan * 0.016 * wNose;
                  dSum += rDelta.nose * wNose;
                }
                // Cheeks
                const wCheek = Math.exp(-Math.pow((ny0 - 0.05) / 0.09, 2)) * Math.exp(-Math.pow((Math.abs(nx0) - 0.20) / 0.10, 2)) * frontMask;
                if (Math.abs(rDelta.cheeks) > 0.01 && wCheek > 0.05) {
                  x0 += Math.sign(x0) * rDelta.cheeks * wSpan * 0.032 * wCheek;
                  z0 -= rDelta.cheeks * dSpan * 0.028 * wCheek;
                  dSum += rDelta.cheeks * wCheek;
                }
                // Mouth / lips
                const wMouth = Math.exp(-Math.pow((ny0 - 0.15) / 0.065, 2)) * Math.exp(-Math.pow(nx0 / 0.16, 2)) * frontMask;
                if (Math.abs(rDelta.mouth) > 0.01 && wMouth > 0.05) {
                  x0 *= (1.0 + rDelta.mouth * 0.055 * wMouth);
                  z0 -= rDelta.mouth * dSpan * 0.028 * wMouth;
                  dSum += rDelta.mouth * wMouth;
                }
                // Jaw / chin (lower front)
                const wJaw = Math.max(0, Math.min(1, (ny0 - 0.10) / 0.24)) * Math.exp(-Math.pow(nx0 / 0.28, 2)) * frontMask;
                if (Math.abs(rDelta.jaw) > 0.01 && wJaw > 0.05) {
                  y0 += rDelta.jaw * hSpan * 0.052 * wJaw;
                  dSum += rDelta.jaw * wJaw;
                }
                // Tongue (inner mouth center)
                const wTongue = Math.exp(-Math.pow((ny0 - 0.15) / 0.045, 2)) * Math.exp(-Math.pow(nx0 / 0.08, 2)) * frontMask;
                if (Math.abs(rDelta.tongue) > 0.01 && wTongue > 0.05) {
                  z0 -= rDelta.tongue * dSpan * 0.038 * wTongue;
                  y0 += rDelta.tongue * hSpan * 0.018 * wTongue;
                  dSum += rDelta.tongue * wTongue;
                }
                vTint[i] = dSum;
              }
            }
            // Yaw around Y
            const x1 = x0 * cosY + z0 * sinY;
            const z1 = -x0 * sinY + z0 * cosY;
            // Pitch around X
            const y2 = y0 * cosP - z1 * sinP;
            const z2 = y0 * sinP + z1 * cosP;
            rx[i] = x1; ry[i] = y2; rz[i] = z2;
            const persp = camDist / Math.max(span * 0.4, camDist + z2);
            sx[i] = W * 0.5 + x1 * scale * persp;
            sy[i] = H * 0.5 + y2 * scale * persp;
          }

          // Collect visible faces + z-sort back-to-front
          const order = [];
          const flum = new Float32Array(nf);
          for (let fi = 0; fi < nf; fi++) {
            const a = faces[fi * 3], b = faces[fi * 3 + 1], c = faces[fi * 3 + 2];
            const ux = rx[b] - rx[a], uy = ry[b] - ry[a], uz = rz[b] - rz[a];
            const vx = rx[c] - rx[a], vy = ry[c] - ry[a], vz = rz[c] - rz[a];
            let nx = uy * vz - uz * vy;
            let ny = uz * vx - ux * vz;
            let nz = ux * vy - uy * vx;
            const len = Math.hypot(nx, ny, nz) || 1e-6;
            nx /= len; ny /= len; nz /= len;
            // Flip winding tolerance: check 2D screen cross product so only front-facing faces draw
            const cr2 = (sx[b] - sx[a]) * (sy[c] - sy[a]) - (sy[b] - sy[a]) * (sx[c] - sx[a]);
            if (renderMode === "solid" && nz > 0.15) continue;
            // Ensure normal points toward viewer (-Z) for lighting
            const snz = nz > 0 ? -nz : nz;
            const snx = nz > 0 ? -nx : nx;
            const sny = nz > 0 ? -ny : ny;
            const key = Math.max(0, snx * 0.36 + sny * -0.44 + snz * -0.82);
            const fill = Math.max(0, snx * -0.70 + sny * 0.14 + snz * -0.70);
            const rim = Math.pow(Math.max(0, 1.0 + snz), 2.5) * 0.18;
            flum[fi] = Math.min(1.22, 0.24 + 0.62 * key + 0.24 * fill + rim);
            order.push({ fi, z: (rz[a] + rz[b] + rz[c]) / 3 });
          }
          order.sort((p, q) => q.z - p.z);

          if (renderMode === "wire") {
            ctx.lineWidth = 0.7;
            for (const item of order) {
              const fi = item.fi;
              const a = faces[fi * 3], b = faces[fi * 3 + 1], c = faces[fi * 3 + 2];
              const r = fcols ? fcols[fi * 3] : 66;
              const g = fcols ? fcols[fi * 3 + 1] : 212;
              const bl = fcols ? fcols[fi * 3 + 2] : 244;
              ctx.strokeStyle = `rgba(${r},${g},${bl},0.52)`;
              ctx.beginPath();
              ctx.moveTo(sx[a], sy[a]);
              ctx.lineTo(sx[b], sy[b]);
              ctx.lineTo(sx[c], sy[c]);
              ctx.closePath();
              ctx.stroke();
            }
          } else {
            ctx.lineWidth = 0.45;
            for (const item of order) {
              const fi = item.fi;
              const a = faces[fi * 3], b = faces[fi * 3 + 1], c = faces[fi * 3 + 2];
              const l = flum[fi];
              const r0 = fcols ? fcols[fi * 3] : 54;
              const g0 = fcols ? fcols[fi * 3 + 1] : 152;
              const b0 = fcols ? fcols[fi * 3 + 2] : 245;
              let r = Math.min(255, Math.round(r0 * l));
              let g = Math.min(255, Math.round(g0 * l));
              let bl = Math.min(255, Math.round(b0 * l));
              if (vTint) {
                const td = (vTint[a] + vTint[b] + vTint[c]) / 3;
                if (Math.abs(td) > 0.04) {
                  const k = Math.min(0.45, Math.abs(td) * 0.42);
                  if (td > 0) { r = Math.round(r * (1 - k) + 66 * k); g = Math.round(g * (1 - k) + 232 * k); bl = Math.round(bl * (1 - k) + 255 * k); }
                  else { r = Math.round(r * (1 - k) + 255 * k); g = Math.round(g * (1 - k) + 185 * k); bl = Math.round(bl * (1 - k) + 45 * k); }
                }
              }
              const col = `rgb(${r},${g},${bl})`;
              ctx.fillStyle = col;
              ctx.strokeStyle = col;
              ctx.beginPath();
              ctx.moveTo(sx[a], sy[a]);
              ctx.lineTo(sx[b], sy[b]);
              ctx.lineTo(sx[c], sy[c]);
              ctx.closePath();
              ctx.fill();
              ctx.stroke();
            }
          }
          updateGainHud();
        };

        const loadFrameVerts = async (idx, note = "") => {
          if (!orbitData || !orbitData.vertFiles.length) return;
          curFrameIdx = Math.max(0, Math.min(orbitData.vertFiles.length - 1, idx));
          const fnum = (orbitData.startFrame || 0) + curFrameIdx;
          vpScrub.value = String(curFrameIdx);
          vpFrameLbl.textContent = `F${fnum}`;
          vpBadge.style.display = "block";
          vpBadge.textContent = note ? `F${fnum} · ${note}` : `F${fnum}${selectedChannel ? " · " + selectedChannel : ""}`;
          if (vertCache.has(curFrameIdx)) {
            curVerts = vertCache.get(curFrameIdx);
            vpHint.style.display = "none";
            render3D();
            return;
          }
          const fn = orbitData.vertFiles[curFrameIdx];
          try {
            const resp = await fetch(`/gnm_pro/livefit?file=${encodeURIComponent(fn)}&t=${orbitData.stamp}`);
            if (!resp.ok) return;
            const buf = await resp.arrayBuffer();
            const arr = new Float32Array(buf);
            vertCache.set(curFrameIdx, arr);
            curVerts = arr;
            vpHint.style.display = "none";
            render3D();
          } catch {}
        };

        // Mouse/touch orbit controls
        vpWrap.addEventListener("pointerdown", (e) => {
          if (e.target.tagName === "BUTTON") return;
          isDragging = true;
          lastX = e.clientX;
          lastY = e.clientY;
          vpWrap.style.cursor = "grabbing";
          vpWrap.setPointerCapture?.(e.pointerId);
        });
        vpWrap.addEventListener("pointermove", (e) => {
          if (!isDragging) return;
          const dx = e.clientX - lastX;
          const dy = e.clientY - lastY;
          lastX = e.clientX;
          lastY = e.clientY;
          yaw -= dx * 0.011;
          pitch = Math.max(-1.35, Math.min(1.35, pitch + dy * 0.011));
          render3D();
        });
        const endDrag = () => { isDragging = false; vpWrap.style.cursor = "grab"; };
        vpWrap.addEventListener("pointerup", endDrag);
        vpWrap.addEventListener("pointercancel", endDrag);
        vpWrap.addEventListener("wheel", (e) => {
          e.preventDefault();
          zoom = Math.max(0.45, Math.min(3.5, zoom * (e.deltaY > 0 ? 0.92 : 1.09)));
          render3D();
        }, { passive: false });
        vpWrap.addEventListener("dblclick", () => {
          yaw = 0; pitch = 0; zoom = 1.0; render3D();
        });

        solidBtn.onclick = () => { renderMode = "solid"; solidBtn.style.cssText = btnStyle(true); wireBtn.style.cssText = btnStyle(false); render3D(); };
        wireBtn.onclick = () => { renderMode = "wire"; solidBtn.style.cssText = btnStyle(false); wireBtn.style.cssText = btnStyle(true); render3D(); };
        rstOrbBtn.onclick = () => { yaw = 0; pitch = 0; zoom = 1.0; render3D(); };

        // Live-update HUD when user drags any of the 7 region gain sliders
        const _origWidgetCheck = setInterval(() => {
          if (!root.isConnected) { clearInterval(_origWidgetCheck); return; }
          const sig = JSON.stringify(readGainMap());
          if (sig !== _lastGainSig) {
            _lastGainSig = sig;
            updateGainHud();
            render3D();
          }
        }, 120);

        const stopExprPlay = () => {
          if (exprTimer) { clearInterval(exprTimer); exprTimer = null; }
          vpPlay.textContent = "▶ Play";
        };
        vpPlay.onclick = () => {
          if (!orbitData || !orbitData.vertFiles.length) return;
          if (exprTimer) { stopExprPlay(); return; }
          vpPlay.textContent = "⏸ Pause";
          exprTimer = setInterval(() => {
            loadFrameVerts((curFrameIdx + 1) % orbitData.vertFiles.length);
          }, Math.max(16, Math.round(1000 / Math.max(1, orbitData.fps || 24))));
        };
        vpScrub.oninput = () => {
          stopExprPlay();
          loadFrameVerts(parseInt(vpScrub.value, 10) || 0);
        };
        this._gnmJumpExprFrame = (idx, label) => {
          stopExprPlay();
          selectedChannel = label || "";
          loadFrameVerts(idx, label);
        };

        // Channel list helpers
        const getOverridesWidget = () => (this.widgets || []).find((w) => w.name === "overrides_json");
        const readOverrides = () => {
          const w = getOverridesWidget();
          try { const p = JSON.parse(w?.value || "{}"); return p && typeof p === "object" ? p : {}; } catch { return {}; }
        };
        const writeOverrides = (obj) => {
          const w = getOverridesWidget();
          if (w) w.value = JSON.stringify(obj, null, 2);
        };
        const renderList = () => {
          const q = (search.value || "").trim().toLowerCase();
          const ov = readOverrides();
          list.innerHTML = "";
          const filtered = channels.filter(
            (c) =>
              (activeRegion === "all" || c.region === activeRegion) &&
              (!q || c.name.toLowerCase().includes(q) || c.region.toLowerCase().includes(q))
          );
          if (!filtered.length) {
            const empty = document.createElement("div");
            empty.style.cssText = "color:#9ca3af;font-size:10px;padding:4px;";
            empty.textContent = channels.length ? "No matching channels." : "No solve data yet.";
            list.appendChild(empty);
            return;
          }
          const readOverallClamp = () => {
            const cw = (this.widgets || []).find((w) => w.name === "overall_clamp");
            return cw ? (parseFloat(cw.value ?? 1.5) || 1.5) : 1.5;
          };
          const regionGains = readGainMap();
          const clampMax = readOverallClamp();

          for (const ch of filtered) {
            const row = document.createElement("div");
            const curOv = typeof ov[ch.name] === "number" ? ov[ch.name] : 1.0;
            const isMod = Math.abs(curOv - 1.0) > 1e-4;
            const rGain = typeof regionGains[ch.region] === "number" ? regionGains[ch.region] : 1.0;
            const basePeak = typeof ch.raw_peak === "number" ? ch.raw_peak : ch.peak;
            const calcEff = (m) => Math.min(clampMax, Math.max(0, basePeak * rGain * m));

            row.style.cssText =
              `display:grid;grid-template-columns:118px 1fr 40px 44px 20px;gap:4px;align-items:center;background:${isMod ? "#142636" : "#161b24"};border:1px solid ${isMod ? "#22d3ee55" : "transparent"};padding:3px 5px;border-radius:4px;`;

            const nm = document.createElement("span");
            nm.textContent = ch.name;
            nm.title = `Click to jump 3D orbit viewport to peak frame (${ch.peak_idx})`;
            nm.style.cssText = `font-family:monospace;font-size:10px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;cursor:pointer;color:${isMod ? "#67e8f9" : "#bfeaff"};`;
            nm.onclick = () => { this._gnmJumpExprFrame?.(ch.peak_idx, `${ch.name} = ${calcEff(curOv).toFixed(2)}`); };

            const slider = document.createElement("input");
            slider.type = "range";
            slider.min = "0";
            slider.max = "3";
            slider.step = "0.05";
            slider.value = String(curOv);
            slider.title = `Drag to scale ${ch.name} (0.00× – 3.00×)`;
            slider.style.cssText = "width:100%;height:12px;margin:0;cursor:pointer;accent-color:#38bdf8;";

            const pk = document.createElement("span");
            pk.textContent = calcEff(curOv).toFixed(2);
            pk.title = `Effective peak = min(${clampMax.toFixed(2)}, raw ${basePeak.toFixed(2)} × ${ch.region} ${rGain.toFixed(2)} × mult)`;
            pk.style.cssText = `font-family:monospace;font-size:10px;color:${isMod ? "#67e8f9" : "#86efac"};text-align:right;`;

            const mult = document.createElement("input");
            mult.type = "number";
            mult.step = "0.05"; mult.min = "0"; mult.max = "3";
            mult.value = curOv.toFixed(2);
            mult.style.cssText =
              "width:42px;background:#0b0e14;color:#e5e7eb;border:1px solid #334155;border-radius:3px;padding:1px 2px;font-size:10px;text-align:right;";

            const rstOne = document.createElement("button");
            rstOne.textContent = "↺";
            rstOne.title = `Reset only ${ch.name} to 1.00`;
            rstOne.style.cssText =
              `width:20px;height:18px;padding:0;border-radius:3px;border:1px solid ${isMod ? "#2b6b8f" : "#252f3f"};background:${isMod ? "#132c3d" : "#111620"};color:${isMod ? "#7ae6ff" : "#4b5563"};cursor:pointer;font-size:11px;line-height:1;`;

            const applyChannelVal = (val) => {
              const v = Math.max(0, Math.min(3, Number.isNaN(val) ? 1.0 : Math.round(val * 100) / 100));
              const latest = readOverrides();
              const mod = Math.abs(v - 1.0) > 1e-4;
              if (!mod) delete latest[ch.name];
              else latest[ch.name] = v;
              writeOverrides(latest);
              slider.value = String(v);
              mult.value = v.toFixed(2);
              pk.textContent = calcEff(v).toFixed(2);
              pk.style.color = mod ? "#67e8f9" : "#86efac";
              nm.style.color = mod ? "#67e8f9" : "#bfeaff";
              row.style.background = mod ? "#142636" : "#161b24";
              row.style.borderColor = mod ? "#22d3ee55" : "transparent";
              rstOne.style.borderColor = mod ? "#2b6b8f" : "#252f3f";
              rstOne.style.background = mod ? "#132c3d" : "#111620";
              rstOne.style.color = mod ? "#7ae6ff" : "#4b5563";
              render3D();
              this.setDirtyCanvas?.(true, true);
            };

            slider.oninput = () => applyChannelVal(parseFloat(slider.value));
            mult.oninput = () => {
              const v = parseFloat(mult.value);
              if (!Number.isNaN(v)) applyChannelVal(v);
            };
            mult.onchange = () => applyChannelVal(parseFloat(mult.value));
            rstOne.onclick = () => applyChannelVal(1.0);

            row.append(nm, slider, pk, mult, rstOne);
            list.appendChild(row);
          }
        };
        const renderPills = () => {
          regionsRow.innerHTML = "";
          for (const r of regions) {
            const btn = document.createElement("button");
            btn.textContent = r;
            btn.style.cssText = `border:none;border-radius:10px;padding:2px 7px;cursor:pointer;font-size:10px;text-transform:capitalize;background:${
              activeRegion === r ? "#2563eb" : "#1f2937"
            };color:#e5e7eb;`;
            btn.onclick = () => { activeRegion = r; renderPills(); renderList(); };
            regionsRow.appendChild(btn);
          }
        };
        search.oninput = renderList;
        resetBtn.onclick = () => { writeOverrides({}); renderList(); };
        renderPills();

        root.append(vpWrap, vpCtrl, top, regionsRow, peakBanner, list);

        this._gnmLoadExpr = async (payload) => {
          channels = payload?.channels || [];
          const fnum = (payload?.start_frame || 0) + (payload?.peak_idx || 0);
          peakBanner.textContent = `Peak (${payload?.peak_mode}): F${fnum} (idx ${payload?.peak_idx}) | score ${payload?.peak_score} — click any channel to jump`;
          renderList();
          stopExprPlay();

          const o3 = payload?.orbit3d;
          if (!o3 || !o3.faces_file || !o3.vert_files?.length) return;
          vertCache.clear();
          const stamp = o3.stamp || Date.now();
          try {
            const [fResp, cResp] = await Promise.all([
              fetch(`/gnm_pro/livefit?file=${encodeURIComponent(o3.faces_file)}&t=${stamp}`),
              fetch(`/gnm_pro/livefit?file=${encodeURIComponent(o3.fcolors_file)}&t=${stamp}`),
            ]);
            if (!fResp.ok) return;
            const faces = new Int32Array(await fResp.arrayBuffer());
            const fcols = cResp.ok ? new Uint8Array(await cResp.arrayBuffer()) : null;
            orbitData = {
              faces,
              fcols,
              vertFiles: o3.vert_files,
              numVerts: o3.num_verts,
              numFaces: o3.num_faces,
              startFrame: o3.start_frame || 0,
              fps: o3.fps || 24,
              stamp,
            };
            vpScrub.max = String(Math.max(0, o3.vert_files.length - 1));
            selectedChannel = `${payload?.peak_mode || "peak"}`;
            await loadFrameVerts(payload?.peak_idx || 0, `${payload?.peak_mode || "peak"} (${payload?.peak_score})`);
          } catch {}
        };

        this.addDOMWidget("gnm_v5_expr_editor", "custom", root, { serialize: false });
      };
      const origExec = nodeType.prototype.onExecuted;
      nodeType.prototype.onExecuted = function (msg) {
        origExec?.apply(this, arguments);
        const payload = msg?.gnm_expr_editor?.[0];
        if (payload) this._gnmLoadExpr?.(payload);
      };
    }

    // 5. Q-Spider GNM · 3b. Solve Vault (animated spider logo + .qsp version lock + Major/Minor buttons)
    if (nodeData.name === "GNMSolveVault") {
      const origCreate = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        origCreate?.apply(this, arguments);
        _qspEnsureVaultStyles();

        const wrap = document.createElement("div");
        wrap.style.cssText =
          "display:flex;flex-direction:column;gap:6px;padding:8px;background:#0c1118;border:1px solid #1f3344;border-radius:8px;color:#e5e7eb;font-family:sans-serif;font-size:11px;width:100%;box-sizing:border-box;";

        const topRow = document.createElement("div");
        topRow.style.cssText = "display:flex;align-items:center;gap:10px;";

        const logoWrap = document.createElement("div");
        logoWrap.style.cssText =
          "width:42px;height:42px;border-radius:10px;overflow:hidden;border:1px solid #2b4c66;background:#070a0f;flex-shrink:0;display:flex;align-items:center;justify-content:center;";
        const logoImg = document.createElement("img");
        try {
          logoImg.src = new URL("../assets/q_spider_logo.png", import.meta.url).href;
        } catch {
          logoImg.src = "/extensions/Q-Spider-GNM/assets/q_spider_logo.png";
        }
        logoImg.className = "qsp-logo-idle";
        logoImg.style.cssText = "width:100%;height:100%;object-fit:cover;border-radius:9px;transition:all 0.3s ease;";
        logoWrap.appendChild(logoImg);

        const info = document.createElement("div");
        info.style.cssText = "display:flex;flex-direction:column;gap:2px;min-width:0;flex:1;";
        const stateLbl = document.createElement("div");
        stateLbl.style.cssText = "font-family:monospace;font-size:10px;font-weight:700;color:#94a3b8;letter-spacing:0.4px;";
        stateLbl.textContent = "IDLE · Run to lock or load .qsp";
        const subLbl = document.createElement("div");
        subLbl.style.cssText = "font-family:monospace;font-size:9px;color:#64748b;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;";
        subLbl.textContent = ".gnm_vault/ (survives restarts & cache clears)";
        info.append(stateLbl, subLbl);
        topRow.append(logoWrap, info);

        const btnRow = document.createElement("div");
        btnRow.style.cssText = "display:flex;gap:6px;";
        const mkBtn = (txt, bg, border) => {
          const b = document.createElement("button");
          b.textContent = txt;
          b.style.cssText = `flex:1;background:${bg};color:#e5f4ff;border:1px solid ${border};border-radius:5px;padding:4px 6px;cursor:pointer;font-size:10px;font-weight:700;font-family:monospace;`;
          return b;
        };
        const minBtn = mkBtn("+ Minor", "#132c3d", "#2b6b8f");
        const majBtn = mkBtn("+ Major", "#1f2438", "#4f629a");

        const bumpVer = (kind) => {
          const w = (this.widgets || []).find((ww) => ww.name === "version_tag");
          if (!w) return;
          w.value = _qspBumpVersion(w.value, kind);
          if (this.setDirtyCanvas) this.setDirtyCanvas(true, true);
          stateLbl.style.color = "#fbbf24";
          stateLbl.textContent = `READY · ${w.value} (run to save/load)`;
          logoImg.className = "qsp-logo-missing";
        };
        minBtn.onclick = () => bumpVer("minor");
        majBtn.onclick = () => bumpVer("major");
        btnRow.append(minBtn, majBtn);

        const pickRow = document.createElement("div");
        pickRow.style.cssText = "display:flex;gap:5px;align-items:center;";
        const verSelect = document.createElement("select");
        verSelect.style.cssText =
          "flex:1;background:#070a0f;color:#a5f3fc;border:1px solid #2b4c66;border-radius:4px;padding:3px 6px;font-family:monospace;font-size:10px;cursor:pointer;";
        const refreshBtn = document.createElement("button");
        refreshBtn.textContent = "↻";
        refreshBtn.title = "Scan shot folder vault/ for saved .qsp versions";
        refreshBtn.style.cssText =
          "background:#132c3d;color:#a5f3fc;border:1px solid #2b6b8f;border-radius:4px;padding:3px 8px;cursor:pointer;font-size:11px;font-weight:700;";
        pickRow.append(verSelect, refreshBtn);

        const verRow = document.createElement("div");
        verRow.style.cssText = "display:flex;flex-wrap:wrap;gap:4px;";

        const populatePicker = (versions, activeTag, vaultDir) => {
          verSelect.innerHTML = "";
          if (!versions || !versions.length) {
            const opt = document.createElement("option");
            opt.value = "";
            opt.textContent = "No saved .qsp versions yet";
            verSelect.appendChild(opt);
            if (vaultDir) subLbl.textContent = vaultDir;
            return;
          }
          const ph = document.createElement("option");
          ph.value = "";
          ph.textContent = `Pull version (${versions.length} saved)...`;
          verSelect.appendChild(ph);
          for (const item of versions) {
            const v = typeof item === "string" ? item : item.version;
            const sz = typeof item === "string" ? "" : ` · ${item.size_mb} MB`;
            const opt = document.createElement("option");
            opt.value = v;
            opt.textContent = `${v}${sz}`;
            if (v === activeTag) opt.selected = true;
            verSelect.appendChild(opt);
          }
          if (vaultDir) subLbl.textContent = vaultDir;
        };

        const scanVault = async () => {
          const sr = (this.widgets || []).find((w) => w.name === "shot_root_dir")?.value || "";
          const sn = (this.widgets || []).find((w) => w.name === "shot_name")?.value || "sh010_face";
          const vd = (this.widgets || []).find((w) => w.name === "vault_dir")?.value || "";
          const vt = (this.widgets || []).find((w) => w.name === "version_tag")?.value || "v001_001";
          try {
            const q = `shot_root=${encodeURIComponent(sr)}&shot_name=${encodeURIComponent(sn)}&vault_dir=${encodeURIComponent(vd)}`;
            const resp = await fetch(`/gnm_pro/vault_versions?${q}`);
            if (!resp.ok) return;
            const data = await resp.json();
            populatePicker(data.versions || [], vt, data.vault_dir || "");
            const hit = (data.versions || []).find((x) => x.version === vt);
            if (hit) {
              logoImg.className = "qsp-logo-loaded";
              stateLbl.style.color = "#67e8f9";
              stateLbl.textContent = `READY · ${vt} · ${hit.size_mb} MB (in shot folder)`;
            } else if ((data.versions || []).length) {
              logoImg.className = "qsp-logo-idle";
              stateLbl.style.color = "#94a3b8";
              stateLbl.textContent = `${data.versions.length} version(s) found — pick one or run to save ${vt}`;
            } else {
              logoImg.className = "qsp-logo-idle";
              stateLbl.style.color = "#94a3b8";
              stateLbl.textContent = "IDLE · Run to save first .qsp in shot folder";
            }
          } catch {}
        };

        verSelect.onchange = () => {
          const chosen = verSelect.value;
          if (!chosen) return;
          const w = (this.widgets || []).find((ww) => ww.name === "version_tag");
          const mw = (this.widgets || []).find((ww) => ww.name === "mode");
          if (w) w.value = chosen;
          if (mw) mw.value = "load_version";
          logoImg.className = "qsp-logo-loaded";
          stateLbl.style.color = "#67e8f9";
          stateLbl.textContent = `PULL QUEUED · ${chosen} (hit Run)`;
          this.setDirtyCanvas?.(true, true);
        };
        refreshBtn.onclick = scanVault;
        subLbl.textContent = "<shot_root>/<shot_name>/vault/";
        setTimeout(scanVault, 350);

        wrap.append(topRow, btnRow, pickRow, verRow);

        this._gnmUpdateVault = (p) => {
          if (!p) return;
          if (p.state === "loaded" || p.state === "saved") {
            logoImg.className = "qsp-logo-loaded";
            stateLbl.style.color = "#67e8f9";
            wrap.style.borderColor = "#22d3ee";
          } else {
            logoImg.className = "qsp-logo-missing";
            stateLbl.style.color = "#fbbf24";
            wrap.style.borderColor = "#d97706";
          }
          stateLbl.textContent = p.message || `${p.state.toUpperCase()} · ${p.version_tag}`;
          subLbl.textContent = p.vault_dir || p.vault_path || "";
          populatePicker(p.versions || [], p.version_tag, p.vault_dir || "");
          verRow.innerHTML = "";
          for (const v of (p.versions || [])) {
            const pill = document.createElement("button");
            pill.textContent = v;
            const active = v === p.version_tag;
            pill.style.cssText = `border:1px solid ${active ? "#22d3ee" : "#273549"};background:${active ? "#123447" : "#111827"};color:${active ? "#a5f3fc" : "#94a3b8"};border-radius:4px;padding:1px 6px;font-family:monospace;font-size:9px;cursor:pointer;`;
            pill.title = `Switch Vault to ${v} (click Run to load)`;
            pill.onclick = () => {
              const w = (this.widgets || []).find((ww) => ww.name === "version_tag");
              const mw = (this.widgets || []).find((ww) => ww.name === "mode");
              if (w) w.value = v;
              if (mw) mw.value = "load_version";
              stateLbl.style.color = "#67e8f9";
              stateLbl.textContent = `QUEUED LOAD · ${v} (hit Run)`;
              this.setDirtyCanvas?.(true, true);
            };
            verRow.appendChild(pill);
          }
        };

        this.addDOMWidget("gnm_v76_vault_ui", "custom", wrap, { serialize: false });
      };
      const origExec = nodeType.prototype.onExecuted;
      nodeType.prototype.onExecuted = function (msg) {
        origExec?.apply(this, arguments);
        const p = msg?.gnm_vault?.[0];
        if (p) this._gnmUpdateVault?.(p);
      };
    }

    // 6. Q-Spider GNM · 5. Export Shot Folders (Major / Minor Version Up bar)
    if (nodeData.name === "GNMExportShot") {
      const origCreate = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        origCreate?.apply(this, arguments);

        const bar = document.createElement("div");
        bar.style.cssText =
          "display:flex;align-items:center;gap:6px;padding:5px 7px;background:#0c1118;border:1px solid #1f3344;border-radius:6px;color:#e5e7eb;font-family:monospace;font-size:10px;width:100%;box-sizing:border-box;";
        const lbl = document.createElement("span");
        lbl.style.cssText = "flex:1;color:#7ae6ff;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;";
        const refreshLbl = () => {
          const sw = (this.widgets || []).find((w) => w.name === "shot_name");
          const vw = (this.widgets || []).find((w) => w.name === "version_tag");
          lbl.textContent = `${sw?.value || "sh010_face"}/${vw?.value || "v001_001"}/`;
        };
        const mkB = (txt, bg, bdr) => {
          const b = document.createElement("button");
          b.textContent = txt;
          b.style.cssText = `background:${bg};color:#e5f4ff;border:1px solid ${bdr};border-radius:4px;padding:2px 7px;cursor:pointer;font-size:10px;font-weight:700;font-family:monospace;`;
          return b;
        };
        const minBtn = mkB("+ Minor", "#132c3d", "#2b6b8f");
        const majBtn = mkB("+ Major", "#1f2438", "#4f629a");
        const doBump = (kind) => {
          const vw = (this.widgets || []).find((w) => w.name === "version_tag");
          if (!vw) return;
          vw.value = _qspBumpVersion(vw.value, kind);
          refreshLbl();
          this.setDirtyCanvas?.(true, true);
        };
        minBtn.onclick = () => doBump("minor");
        majBtn.onclick = () => doBump("major");
        bar.append(lbl, minBtn, majBtn);
        refreshLbl();
        const tmr = setInterval(() => {
          if (!bar.isConnected) { clearInterval(tmr); return; }
          refreshLbl();
        }, 400);
        this.addDOMWidget("gnm_v76_export_ver", "custom", bar, { serialize: false });
      };
    }
  },
});
app.registerExtension({
  name: "qspider.gnm.video_comparer",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "GNMVideoComparer") return;

    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onCreated?.apply(this, arguments);
      this.size = [Math.max(this.size?.[0] || 0, 560), Math.max(this.size?.[1] || 0, 440)];

      const wrap = document.createElement("div");
      wrap.style.cssText =
        "width:100%;display:flex;flex-direction:column;gap:8px;background:#0e1218;" +
        "border:1px solid #1f3344;border-radius:10px;padding:10px;box-sizing:border-box;color:#e6f4ff;font-family:Inter,system-ui,sans-serif;";

      // Header bar with Q-Spider GNM emblem + Wipe / 3-Up toggle
      const header = document.createElement("div");
      header.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:8px;";
      const brand = document.createElement("div");
      brand.style.cssText = "display:flex;align-items:center;gap:8px;font-weight:700;font-size:12px;letter-spacing:0.03em;color:#62e6ff;";
      brand.innerHTML =
        `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#62e6ff" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">` +
        `<polygon points="12,2 21,7 21,17 12,22 3,17 3,7" stroke="#2aa8c9" fill="#0d1c26"/>` +
        `<circle cx="12" cy="11" r="2.2" fill="#62e6ff"/><ellipse cx="12" cy="15.2" rx="2.4" ry="2.8" fill="#62e6ff"/>` +
        `<path d="M9.8 10L6.5 7.5M14.2 10L17.5 7.5M9.6 12L5.5 11.5M14.4 12L18.5 11.5M9.8 14L6 16M14.2 14L18 16"/>` +
        `</svg><span>Q-Spider GNM · Video Comparer</span>`;

      const modeBtn = document.createElement("button");
      modeBtn.textContent = "Switch to 3-Up View";
      modeBtn.style.cssText =
        "cursor:pointer;background:#162432;color:#cfefff;border:1px solid #2b4c66;border-radius:6px;" +
        "padding:4px 10px;font-size:11px;font-weight:600;";
      header.appendChild(brand);
      header.appendChild(modeBtn);
      wrap.appendChild(header);

      // Wipe container
      const stage = document.createElement("div");
      stage.style.cssText =
        "position:relative;width:100%;aspect-ratio:16/9;background:#070a0f;border-radius:8px;overflow:hidden;border:1px solid #1e2d3b;user-select:none;touch-action:none;";

      const vLeft = document.createElement("video");
      const vRight = document.createElement("video");
      const vThird = document.createElement("video");
      [vLeft, vRight, vThird].forEach((v) => {
        v.muted = true;
        v.loop = true;
        v.playsInline = true;
        v.preload = "auto";
        v.style.cssText = "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#070a0f;pointer-events:none;";
      });

      const rightClip = document.createElement("div");
      rightClip.style.cssText = "position:absolute;inset:0;clip-path:inset(0 0 0 50%);pointer-events:none;";
      rightClip.appendChild(vRight);

      const handle = document.createElement("div");
      handle.style.cssText =
        "position:absolute;top:0;bottom:0;left:50%;width:2px;background:#62e6ff;cursor:ew-resize;transform:translateX(-1px);z-index:10;";
      const knob = document.createElement("div");
      knob.textContent = "↔";
      knob.style.cssText =
        "position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);width:28px;height:28px;border-radius:50%;" +
        "background:#e6f9ff;color:#0b1c26;font-weight:800;font-size:13px;display:flex;align-items:center;justify-content:center;" +
        "box-shadow:0 2px 10px rgba(0,0,0,0.55);border:2px solid #2cc7e8;";
      handle.appendChild(knob);

      const lblL = document.createElement("div");
      const lblR = document.createElement("div");
      const lblStyle =
        "position:absolute;bottom:8px;padding:3px 8px;border-radius:6px;background:rgba(10,14,20,0.82);" +
        "color:#eaf8ff;font-size:11px;font-weight:600;border:1px solid rgba(98,230,255,0.28);pointer-events:none;z-index:8;";
      lblL.style.cssText = lblStyle + "left:8px;";
      lblR.style.cssText = lblStyle + "right:8px;";
      lblL.textContent = "Input RGB";
      lblR.textContent = "Overlay";

      stage.appendChild(vLeft);
      stage.appendChild(rightClip);
      stage.appendChild(lblL);
      stage.appendChild(lblR);
      stage.appendChild(handle);
      wrap.appendChild(stage);

      // 3-Up side-by-side grid
      const grid3 = document.createElement("div");
      grid3.style.cssText = "display:none;width:100%;grid-template-columns:1fr 1fr 1fr;gap:6px;";
      const makeCell = (title) => {
        const c = document.createElement("div");
        c.style.cssText = "position:relative;aspect-ratio:16/9;background:#070a0f;border-radius:6px;overflow:hidden;border:1px solid #1e2d3b;";
        const t = document.createElement("div");
        t.style.cssText = lblStyle + "bottom:6px;left:6px;font-size:10px;";
        t.textContent = title;
        c.appendChild(t);
        return { box: c, label: t };
      };
      const cellL = makeCell("Input RGB");
      const cellR = makeCell("Overlay");
      const cellT = makeCell("Wireframe");
      grid3.appendChild(cellL.box);
      grid3.appendChild(cellR.box);
      grid3.appendChild(cellT.box);
      wrap.appendChild(grid3);

      // Sync controls bar
      const ctrl = document.createElement("div");
      ctrl.style.cssText = "display:flex;align-items:center;gap:8px;";
      const playBtn = document.createElement("button");
      playBtn.textContent = "⏸ Pause";
      playBtn.style.cssText =
        "cursor:pointer;background:#162432;color:#e6f4ff;border:1px solid #2b4c66;border-radius:6px;padding:4px 10px;font-size:11px;font-weight:600;min-width:68px;";
      const scrub = document.createElement("input");
      scrub.type = "range";
      scrub.min = "0";
      scrub.max = "1000";
      scrub.value = "0";
      scrub.style.cssText = "flex:1;accent-color:#42d4f4;";
      const timeLbl = document.createElement("span");
      timeLbl.textContent = "0.00s";
      timeLbl.style.cssText = "font-size:11px;color:#8cc7db;min-width:44px;text-align:right;font-variant-numeric:tabular-nums;";
      ctrl.appendChild(playBtn);
      ctrl.appendChild(scrub);
      ctrl.appendChild(timeLbl);
      wrap.appendChild(ctrl);

      // Drag wipe logic
      let splitPct = 50;
      let dragging = false;
      const setSplit = (pct) => {
        splitPct = Math.max(0, Math.min(100, pct));
        rightClip.style.clipPath = `inset(0 0 0 ${splitPct}%)`;
        handle.style.left = `${splitPct}%`;
      };
      const updateFromClientX = (cx) => {
        const rect = stage.getBoundingClientRect();
        if (rect.width > 0) setSplit(((cx - rect.left) / rect.width) * 100);
      };
      stage.addEventListener("pointerdown", (e) => {
        dragging = true;
        stage.setPointerCapture(e.pointerId);
        updateFromClientX(e.clientX);
      });
      stage.addEventListener("pointermove", (e) => { if (dragging) updateFromClientX(e.clientX); });
      stage.addEventListener("pointerup", () => { dragging = false; });

      // Mode switch (Wipe <-> 3-Up)
      let is3Up = false;
      modeBtn.addEventListener("click", () => {
        is3Up = !is3Up;
        if (is3Up) {
          stage.style.display = "none";
          grid3.style.display = "grid";
          [vLeft, vRight, vThird].forEach((v) => {
            v.style.cssText = "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#070a0f;";
          });
          cellL.box.insertBefore(vLeft, cellL.label);
          cellR.box.insertBefore(vRight, cellR.label);
          cellT.box.insertBefore(vThird, cellT.label);
          modeBtn.textContent = "Switch to Wipe View";
        } else {
          grid3.style.display = "none";
          stage.style.display = "block";
          [vLeft, vRight].forEach((v) => {
            v.style.cssText = "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#070a0f;pointer-events:none;";
          });
          stage.insertBefore(vLeft, rightClip);
          rightClip.appendChild(vRight);
          modeBtn.textContent = "Switch to 3-Up View";
        }
        if (vLeft.paused) { [vLeft, vRight, vThird].forEach((v) => v.pause()); }
        else { [vLeft, vRight, vThird].forEach((v) => v.play().catch(() => {})); }
      });

      // Play/Pause + synced scrubbing
      playBtn.addEventListener("click", () => {
        if (vLeft.paused) {
          const t = vLeft.currentTime;
          [vRight, vThird].forEach((v) => { if (v.src) v.currentTime = t; });
          [vLeft, vRight, vThird].forEach((v) => { if (v.src) v.play().catch(() => {}); });
          playBtn.textContent = "⏸ Pause";
        } else {
          [vLeft, vRight, vThird].forEach((v) => v.pause());
          playBtn.textContent = "▶ Play";
        }
      });

      scrub.addEventListener("input", () => {
        if (!vLeft.duration || !isFinite(vLeft.duration)) return;
        const t = (parseFloat(scrub.value) / 1000) * vLeft.duration;
        [vLeft, vRight, vThird].forEach((v) => { if (v.src) v.currentTime = t; });
        timeLbl.textContent = `${t.toFixed(2)}s`;
      });

      vLeft.addEventListener("timeupdate", () => {
        if (!vLeft.duration || !isFinite(vLeft.duration)) return;
        scrub.value = String(Math.round((vLeft.currentTime / vLeft.duration) * 1000));
        timeLbl.textContent = `${vLeft.currentTime.toFixed(2)}s`;
        // Keep right & third gently locked within 60ms
        [vRight, vThird].forEach((v) => {
          if (v.src && Math.abs(v.currentTime - vLeft.currentTime) > 0.06) {
            v.currentTime = vLeft.currentTime;
          }
        });
      });

      this._qspCmp = { vLeft, vRight, vThird, lblL, lblR, cellL, cellR, cellT, playBtn };
      this.addDOMWidget("gnm_video_comparer", "custom", wrap, { serialize: false });
      return r;
    };

    const onExec = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (msg) {
      onExec?.apply(this, arguments);
      const d = msg?.gnm_comparer?.[0];
      if (!d || !this._qspCmp) return;
      const { vLeft, vRight, vThird, lblL, lblR, cellL, cellR, cellT, playBtn } = this._qspCmp;
      lblL.textContent = d.left_label || "Input RGB";
      lblR.textContent = d.right_label || "Overlay";
      cellL.label.textContent = d.left_label || "Input RGB";
      cellR.label.textContent = d.right_label || "Overlay";
      cellT.label.textContent = d.third_label || "Wireframe";
      if (d.left_url) vLeft.src = d.left_url;
      if (d.right_url) vRight.src = d.right_url;
      if (d.third_url) vThird.src = d.third_url;
      [vLeft, vRight, vThird].forEach((v) => {
        if (v.src) {
          v.currentTime = 0;
          v.play().catch(() => {});
        }
      });
      playBtn.textContent = "⏸ Pause";
    };
  },
});
// --- Q-Spider GNM Title Bar Logo Badge (draws on EVERY Q-Spider GNM node) ---
const _QSPIDER_NODES = new Set([
  "GNMModelLoader", "GNMPlateLoader", "GNMSolveSequence", "GNMSolveVault", "GNMAdjustFit",
  "GNMExpressionEditor", "GNMExportShot", "GNMVideoPreview", "GNMVideoComparer",
  "GNMExportSummary",
]);

const _qSpiderLogoImg = new Image();
_qSpiderLogoImg.crossOrigin = "anonymous";
let _qSpiderLogoReady = false;
_qSpiderLogoImg.onload = () => {
  _qSpiderLogoReady = true;
  if (app?.graph) app.graph.setDirtyCanvas(true, true);
};
// Resolve relative to current JS extension URL so it works under ANY custom_nodes folder name!
try {
  _qSpiderLogoImg.src = new URL("../assets/q_spider_logo.png", import.meta.url).href;
} catch {
  _qSpiderLogoImg.src = "/extensions/Q-Spider-GNM/assets/q_spider_logo.png";
}

app.registerExtension({
  name: "qspider.gnm.title_logo_badge",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!_QSPIDER_NODES.has(nodeData.name)) return;
    const origDrawFG = nodeType.prototype.onDrawForeground;
    nodeType.prototype.onDrawForeground = function (ctx) {
      origDrawFG?.apply(this, arguments);
      if (this.flags?.collapsed || !_qSpiderLogoReady) return;
      const sz = 22;
      const x = this.size[0] - sz - 8;
      const y = -sz - 4;
      ctx.save();
      ctx.beginPath();
      ctx.roundRect(x, y, sz, sz, 5);
      ctx.clip();
      ctx.drawImage(_qSpiderLogoImg, x, y, sz, sz);
      ctx.restore();
    };
  },
});
