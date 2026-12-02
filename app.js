/* Mini App «Замена фона» — нейросеть работает прямо в браузере телефона.
   Модель: RMBG-1.4 (ONNX, квантованная), ~44 МБ, кэшируется браузером. */
(() => {
  "use strict";

  const tg = window.Telegram && window.Telegram.WebApp;
  if (tg) {
    tg.ready();
    tg.expand();
    try {
      tg.setHeaderColor("#0b0f16");
      tg.setBackgroundColor("#0b0f16");
    } catch (e) {}
  }

  const $ = (id) => document.getElementById(id);
  const overlay = $("overlay");
  const overlayText = $("overlayText");
  const overlayHint = $("overlayHint");
  const bar = $("bar");
  const barFill = $("barFill");
  const toastEl = $("toast");
  const stepUpload = $("stepUpload");
  const stepEditor = $("stepEditor");
  const stepResult = $("stepResult");
  const fileInput = $("fileInput");
  const customInput = $("customBgInput");
  const previewImg = $("previewImg");
  const resultImg = $("resultImg");
  const tabsEl = $("tabs");
  const gridEl = $("grid");
  const shadowToggle = $("shadowToggle");
  const relightToggle = $("relightToggle");

  const SIZE = 1024;
  const MAX_SIDE = 1600;
  const state = { bitmap: null, cutout: null, bbox: null, bg: "studio:0", tab: "studio", busy: false };

  /* ---------------- служебное ---------------- */

  let toastTimer = null;
  function toast(text) {
    toastEl.textContent = text;
    toastEl.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => (toastEl.hidden = true), 3600);
  }

  let ticker = null;
  function loading(on, text, hint) {
    overlay.hidden = !on;
    if (text) overlayText.textContent = text;
    if (hint !== undefined) overlayHint.textContent = hint;
    state.busy = on;
    clearInterval(ticker);
    if (on) {
      const started = Date.now();
      ticker = setInterval(() => {
        const s = Math.round((Date.now() - started) / 1000);
        if (s > 3) overlayHint.textContent = `${s} с… не закрывай экран`;
      }, 1000);
    }
  }

  function setBar(part) {
    bar.hidden = part === null;
    if (part !== null) barFill.style.width = Math.round(part * 100) + "%";
  }

  function show(step) {
    stepUpload.hidden = step !== "upload";
    stepEditor.hidden = step !== "editor";
    stepResult.hidden = step !== "result";
    $("resetBtn").hidden = step === "upload";
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  /* ---------------- модель ---------------- */

  const ORT_BASE = new URL("ort/", location.href).href;
  ort.env.wasm.wasmPaths = {
    mjs: ORT_BASE + "ort-wasm-simd-threaded.mjs",
    wasm: ORT_BASE + "ort-wasm-simd-threaded.wasm",
  };
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;

  let sessionPromise = null;

  async function fetchWithProgress(url, onProgress) {
    const response = await fetch(url);
    if (!response.ok) throw new Error("Не удалось загрузить модель");
    const total = Number(response.headers.get("content-length")) || 44403226;
    if (!response.body || !response.body.getReader) return response.arrayBuffer();

    const reader = response.body.getReader();
    const chunks = [];
    let received = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.length;
      onProgress(Math.min(1, received / total));
    }
    const out = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
      out.set(chunk, offset);
      offset += chunk.length;
    }
    return out.buffer;
  }

  async function loadModel() {
    if (!sessionPromise) {
      sessionPromise = (async () => {
        loading(true, "Загружаю нейросеть…", "44 МБ · только первый раз");
        const buffer = await fetchWithProgress("models/rmbg/model.onnx", setBar);
        setBar(1);
        overlayText.textContent = "Готовлю модель…";
        const session = await ort.InferenceSession.create(new Uint8Array(buffer), {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all",
        });
        setBar(null);
        return session;
      })().catch((error) => {
        sessionPromise = null;
        throw error;
      });
    }
    return sessionPromise;
  }

  /* ---------------- вырезание фона ---------------- */

  function sigmoid(x) {
    return 1 / (1 + Math.exp(-x));
  }

  async function cutout(bitmap) {
    const session = await loadModel();

    const input = document.createElement("canvas");
    input.width = SIZE;
    input.height = SIZE;
    const ictx = input.getContext("2d", { willReadFrequently: true });
    ictx.drawImage(bitmap, 0, 0, SIZE, SIZE);
    const pixels = ictx.getImageData(0, 0, SIZE, SIZE).data;

    const n = SIZE * SIZE;
    const data = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) {
      const p = i * 4;
      data[i] = pixels[p] / 255 - 0.5;
      data[n + i] = pixels[p + 1] / 255 - 0.5;
      data[2 * n + i] = pixels[p + 2] / 255 - 0.5;
    }

    loading(true, "Убираю фон…", "1–2 секунды");
    const tensor = new ort.Tensor("float32", data, [1, 3, SIZE, SIZE]);
    const feeds = {};
    feeds[session.inputNames[0]] = tensor;
    const output = await session.run(feeds);
    const result = output[session.outputNames[0]];
    const logits = result.data;

    // Модель отдаёт логиты — переводим в 0…1. Если уже вероятности, не портим.
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < n; i++) {
      const v = logits[i];
      if (v < min) min = v;
      if (v > max) max = v;
    }
    // RMBG-1.4 отдаёт уже вероятности 0…1; сигмоиду применяем только к явным логитам.
    const needsSigmoid = min < -0.5 || max > 1.5;

    const alpha = new Uint8ClampedArray(n);
    for (let i = 0; i < n; i++) {
      let v = logits[i];
      if (needsSigmoid) v = sigmoid(v);
      alpha[i] = Math.max(0, Math.min(255, Math.round(v * 255)));
    }

    // Убираем случайные пятна: оставляем только крупные объекты.
    const bbox = cleanupMask(alpha, SIZE);

    // Оценка цвета фона вокруг объекта — нужна для чистых краёв без каймы.
    const background = estimateBackground(pixels, alpha, SIZE);

    // Вырезаем объект в исходном разрешении
    let width = bitmap.width;
    let height = bitmap.height;
    if (Math.max(width, height) > MAX_SIDE) {
      const k = MAX_SIDE / Math.max(width, height);
      width = Math.round(width * k);
      height = Math.round(height * k);
    }

    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(bitmap, 0, 0, width, height);
    const src = ctx.getImageData(0, 0, width, height);

    const tmp = document.createElement("canvas");
    tmp.width = width;
    tmp.height = height;
    const tctx = tmp.getContext("2d", { willReadFrequently: true });

    // Маска в полном разрешении.
    tctx.drawImage(alphaCanvas(alpha, SIZE), 0, 0, width, height);
    const alphaFull = tctx.getImageData(0, 0, width, height).data;

    // Цвет фона в полном разрешении.
    tctx.clearRect(0, 0, width, height);
    tctx.drawImage(background, 0, 0, width, height);
    const bgFull = tctx.getImageData(0, 0, width, height).data;

    // Чистые края: убираем подмешанный старый фон (тёмная или светлая кайма).
    const d = src.data;
    for (let i = 0; i < d.length; i += 4) {
      const a = alphaFull[i + 3] / 255;
      if (a <= 0.02) {
        d[i + 3] = 0;
        continue;
      }
      if (a < 0.98) {
        const inv = 1 / Math.max(a, 0.35);
        d[i] = clamp255((d[i] - (1 - a) * bgFull[i]) * inv);
        d[i + 1] = clamp255((d[i + 1] - (1 - a) * bgFull[i + 1]) * inv);
        d[i + 2] = clamp255((d[i + 2] - (1 - a) * bgFull[i + 2]) * inv);
      }
      d[i + 3] = Math.round(a * 255);
    }
    ctx.putImageData(src, 0, 0);

    state.bbox = {
      x0: (bbox.x0 / SIZE) * width,
      y0: (bbox.y0 / SIZE) * height,
      x1: (bbox.x1 / SIZE) * width,
      y1: (bbox.y1 / SIZE) * height,
    };

    return canvas;
  }

  function clamp255(v) {
    return v < 0 ? 0 : v > 255 ? 255 : v;
  }

  function alphaCanvas(alpha, size) {
    const c = document.createElement("canvas");
    c.width = size;
    c.height = size;
    const x = c.getContext("2d");
    const img = x.createImageData(size, size);
    const d = img.data;
    for (let i = 0; i < alpha.length; i++) {
      const p = i * 4;
      d[p] = 255;
      d[p + 1] = 255;
      d[p + 2] = 255;
      d[p + 3] = alpha[i];
    }
    x.putImageData(img, 0, 0);
    return c;
  }

  // Оставляем крупные объекты, мелкий мусор модели вырезаем.
  function cleanupMask(alpha, size) {
    const n = size * size;
    const bin = new Uint8Array(n);
    for (let i = 0; i < n; i++) bin[i] = alpha[i] > 110 ? 1 : 0;

    const label = new Int32Array(n);
    const stack = new Int32Array(n);
    const sizes = [];
    let count = 0;

    for (let start = 0; start < n; start++) {
      if (!bin[start] || label[start]) continue;
      count++;
      let sp = 0;
      let sz = 0;
      stack[sp++] = start;
      label[start] = count;
      while (sp) {
        const i = stack[--sp];
        sz++;
        const x = i % size;
        if (x > 0 && bin[i - 1] && !label[i - 1]) { label[i - 1] = count; stack[sp++] = i - 1; }
        if (x < size - 1 && bin[i + 1] && !label[i + 1]) { label[i + 1] = count; stack[sp++] = i + 1; }
        if (i >= size && bin[i - size] && !label[i - size]) { label[i - size] = count; stack[sp++] = i - size; }
        if (i < n - size && bin[i + size] && !label[i + size]) { label[i + size] = count; stack[sp++] = i + size; }
      }
      sizes.push(sz);
    }

    let largest = 0;
    for (let i = 0; i < sizes.length; i++) if (sizes[i] > largest) largest = sizes[i];
    const minKeep = Math.max(200, largest * 0.03);

    // Блоки 8×8 вокруг крупных объектов: всё, что далеко от них, — мусор модели.
    const G = size >> 3;
    const blocks = new Uint8Array(G * G);
    for (let i = 0; i < n; i++) {
      const id = label[i];
      if (!id || sizes[id - 1] < minKeep) continue;
      const x = i % size;
      const y = (i / size) | 0;
      blocks[(y >> 3) * G + (x >> 3)] = 1;
    }

    let x0 = size, y0 = size, x1 = 0, y1 = 0;
    for (let i = 0; i < n; i++) {
      const x = i % size;
      const y = (i / size) | 0;
      if (!blocks[(y >> 3) * G + (x >> 3)]) {
        alpha[i] = 0;
        continue;
      }
      const id = label[i];
      if (id && sizes[id - 1] < minKeep) {
        alpha[i] = 0;
        continue;
      }
      if (alpha[i] > 40) {
        if (x < x0) x0 = x;
        if (y < y0) y0 = y;
        if (x > x1) x1 = x;
        if (y > y1) y1 = y;
      }
    }
    if (x1 <= x0 || y1 <= y0) return { x0: 0, y0: 0, x1: size - 1, y1: size - 1 };
    return { x0, y0, x1, y1 };
  }

  // Цвет фона вокруг объекта: размытие пикселей, взвешенных по (1 - alpha).
  function estimateBackground(pixels, alpha, size) {
    const c = document.createElement("canvas");
    c.width = size;
    c.height = size;
    const x = c.getContext("2d");
    const img = x.createImageData(size, size);
    const d = img.data;
    for (let i = 0, n = size * size; i < n; i++) {
      const p = i * 4;
      d[p] = pixels[p];
      d[p + 1] = pixels[p + 1];
      d[p + 2] = pixels[p + 2];
      d[p + 3] = 255 - alpha[i];
    }
    x.putImageData(img, 0, 0);

    const out = document.createElement("canvas");
    out.width = size;
    out.height = size;
    const o = out.getContext("2d");
    o.filter = "blur(8px)";
    o.drawImage(c, 0, 0);
    o.filter = "none";
    return out;
  }

  /* ---------------- фоны ---------------- */

  const STUDIO = [
    { title: "Светло-серый", top: "#EEF1F5", bottom: "#C8CED8", glow: "rgba(255,255,255,.55)" },
    { title: "Графит", top: "#2A3140", bottom: "#0A0D13", glow: "rgba(110,130,168,.35)" },
    { title: "Тёплый беж", top: "#F4E8D7", bottom: "#D5BE9F", glow: "rgba(255,246,230,.5)" },
    { title: "Глубокий синий", top: "#24446B", bottom: "#07111F", glow: "rgba(91,157,255,.4)" },
    { title: "Белый", top: "#FBFCFD", bottom: "#E1E5EB", glow: "rgba(255,255,255,.5)" },
    { title: "Чёрный", top: "#1A1F29", bottom: "#04050A", glow: "rgba(70,83,110,.35)" },
  ];

  const GRADIENTS = [
    { title: "Индиго", a: "#6366F1", b: "#22D3EE", angle: 35 },
    { title: "Закат", a: "#FB7185", b: "#FDBA74", angle: 25 },
    { title: "Мята", a: "#2DD4BF", b: "#3B82F6", angle: 45 },
    { title: "Неон", a: "#A855F7", b: "#EC4899", angle: 30 },
    { title: "Океан", a: "#0EA5E9", b: "#0F172A", angle: 70 },
    { title: "Аврора", a: "#34D399", b: "#8B5CF6", angle: 20 },
  ];

  const COLORS = [
    { title: "Белый", hex: "#F4F6F9" },
    { title: "Чёрный", hex: "#0A0B0E" },
    { title: "Серый", hex: "#D7DBE2" },
    { title: "Синий", hex: "#2F6BFF" },
    { title: "Изумруд", hex: "#10B981" },
    { title: "Коралл", hex: "#FB5A6A" },
  ];

  const BLUR = [
    { title: "Мягкое", radius: 12, tint: null, gray: false },
    { title: "Сильное", radius: 26, tint: null, gray: false },
    { title: "Мечта", radius: 34, tint: "rgba(255,255,255,.18)", gray: false },
    { title: "Тёмный", radius: 24, tint: "rgba(0,0,0,.38)", gray: false },
    { title: "Светлый", radius: 24, tint: "rgba(255,255,255,.26)", gray: false },
    { title: "Ч/Б", radius: 24, tint: null, gray: true },
  ];

  function coverDraw(ctx, source, W, H, scale) {
    const sw = source.width || source.naturalWidth;
    const sh = source.height || source.naturalHeight;
    const k = Math.max(W / sw, H / sh) * (scale || 1);
    const dw = sw * k;
    const dh = sh * k;
    ctx.drawImage(source, (W - dw) / 2, (H - dh) / 2, dw, dh);
  }

  function paintBackground(ctx, key, W, H) {
    const [category, indexRaw] = String(key).split(":");
    const index = Number(indexRaw) || 0;

    if (category === "checker") {
      const cell = Math.max(12, Math.round(W / 28));
      for (let y = 0; y < H; y += cell) {
        for (let x = 0; x < W; x += cell) {
          ctx.fillStyle = ((x / cell + y / cell) | 0) % 2 ? "#1b2331" : "#141a26";
          ctx.fillRect(x, y, cell, cell);
        }
      }
      return;
    }

    if (category === "blur") {
      const spec = BLUR[index] || BLUR[0];
      ctx.save();
      ctx.filter = `blur(${(spec.radius * W) / 600}px)${spec.gray ? " grayscale(1)" : ""}`;
      coverDraw(ctx, state.bitmap, W, H, 1.12);
      ctx.restore();
      if (spec.tint) {
        ctx.fillStyle = spec.tint;
        ctx.fillRect(0, 0, W, H);
      }
      return;
    }

    if (category === "custom" && state.customBg) {
      coverDraw(ctx, state.customBg, W, H, 1);
      return;
    }

    if (category === "color") {
      const spec = COLORS[index] || COLORS[0];
      ctx.fillStyle = spec.hex;
      ctx.fillRect(0, 0, W, H);
    } else if (category === "gradient") {
      const spec = GRADIENTS[index] || GRADIENTS[0];
      const rad = (spec.angle * Math.PI) / 180;
      const x = Math.cos(rad);
      const y = Math.sin(rad);
      const grad = ctx.createLinearGradient(
        W / 2 - (x * W) / 2,
        H / 2 - (y * H) / 2,
        W / 2 + (x * W) / 2,
        H / 2 + (y * H) / 2
      );
      grad.addColorStop(0, spec.a);
      grad.addColorStop(1, spec.b);
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, W, H);
    } else {
      const spec = STUDIO[index] || STUDIO[0];
      const grad = ctx.createLinearGradient(0, 0, 0, H);
      grad.addColorStop(0, spec.top);
      grad.addColorStop(1, spec.bottom);
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, W, H);

      const glow = ctx.createRadialGradient(W * 0.35, H * 0.1, 0, W * 0.35, H * 0.1, W * 0.9);
      glow.addColorStop(0, spec.glow);
      glow.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, W, H);
    }

  }

  function paintVignette(ctx, W, H) {
    const vignette = ctx.createRadialGradient(W / 2, H / 2, Math.min(W, H) * 0.3, W / 2, H / 2, Math.max(W, H) * 0.78);
    vignette.addColorStop(0, "rgba(0,0,0,0)");
    vignette.addColorStop(1, "rgba(0,0,0,.24)");
    ctx.fillStyle = vignette;
    ctx.fillRect(0, 0, W, H);
  }

  /* ---------------- свет и тени сцены ---------------- */

  function rgb(c) {
    return "rgb(" + Math.round(c[0]) + "," + Math.round(c[1]) + "," + Math.round(c[2]) + ")";
  }

  function rgba(c, a) {
    return "rgba(" + Math.round(c[0]) + "," + Math.round(c[1]) + "," + Math.round(c[2]) + "," + a + ")";
  }

  // Разбираем готовый фон: средний цвет, блики и направление света.
  function analyzeScene(ctx, W, H) {
    const S = 40;
    const tmp = document.createElement("canvas");
    tmp.width = S;
    tmp.height = S;
    const t = tmp.getContext("2d", { willReadFrequently: true });
    t.drawImage(ctx.canvas, 0, 0, S, S);
    const d = t.getImageData(0, 0, S, S).data;

    const n = S * S;
    const lumas = new Float32Array(n);
    const q = [0, 0, 0, 0];
    let r = 0, g = 0, b = 0, sum = 0, maxL = 0;

    for (let y = 0; y < S; y++) {
      for (let x = 0; x < S; x++) {
        const i = y * S + x;
        const p = i * 4;
        const R = d[p], G = d[p + 1], B = d[p + 2];
        r += R;
        g += G;
        b += B;
        const l = 0.2126 * R + 0.7152 * G + 0.0722 * B;
        lumas[i] = l;
        sum += l;
        if (l > maxL) maxL = l;
        q[(x < S / 2 ? 0 : 1) + (y < S / 2 ? 0 : 2)] += l;
      }
    }

    const mean = sum / n;

    let hr = r, hg = g, hb = b, hn = n;
    let sr = 0, sg = 0, sb = 0, sn = 0;
    for (let i = 0; i < n; i++) {
      if (lumas[i] > mean + (maxL - mean) * 0.5) {
        const p = i * 4;
        sr += d[p];
        sg += d[p + 1];
        sb += d[p + 2];
        sn++;
      }
    }
    if (sn > 0) {
      hr = sr / sn;
      hg = sg / sn;
      hb = sb / sn;
      hn = 1;
    }

    const left = q[0] + q[2];
    const right = q[1] + q[3];
    const top = q[0] + q[1];
    const bottom = q[2] + q[3];

    let lx = ((left - right) / (left + right + 1)) * 2.2;
    let ly = ((top - bottom) / (top + bottom + 1)) * 2.2;
    if (Math.hypot(lx, ly) < 0.18) {
      lx = 0.35;
      ly = 0.9;
    }
    const len = Math.hypot(lx, ly) || 1;

    return {
      lx: lx / len,
      ly: ly / len,
      tint: [r / n, g / n, b / n],
      hi: [hr / hn, hg / hn, hb / hn],
      lum: mean,
    };
  }

  function silhouette(src, color) {
    const c = document.createElement("canvas");
    c.width = src.width;
    c.height = src.height;
    const x = c.getContext("2d");
    x.drawImage(src, 0, 0);
    x.globalCompositeOperation = "source-in";
    x.fillStyle = color;
    x.fillRect(0, 0, c.width, c.height);
    return c;
  }

  // Свет на объекте: направление, оттенок и контровой свет из фона.
  function lightSubject(src, scene) {
    const W = src.width;
    const H = src.height;
    const out = document.createElement("canvas");
    out.width = W;
    out.height = H;
    const o = out.getContext("2d");
    o.drawImage(src, 0, 0);

    const lx = scene.lx;
    const ly = scene.ly;
    const cx = W / 2;
    const cy = H / 2;
    const hx = cx + lx * W * 0.7;
    const hy = cy + ly * H * 0.7;

    const layer = document.createElement("canvas");
    layer.width = W;
    layer.height = H;
    const l = layer.getContext("2d");

    // Светотень: светлая сторона — от источника, тёмная — напротив.
    const g = l.createLinearGradient(hx, hy, cx - lx * W * 0.7, cy - ly * H * 0.7);
    g.addColorStop(0, "rgba(255,255,255,1)");
    g.addColorStop(0.5, "rgba(150,150,150,1)");
    g.addColorStop(1, "rgba(30,30,30,1)");
    l.fillStyle = g;
    l.fillRect(0, 0, W, H);
    l.globalCompositeOperation = "destination-in";
    l.drawImage(src, 0, 0);

    o.globalCompositeOperation = "soft-light";
    o.globalAlpha = 0.6;
    o.drawImage(layer, 0, 0);
    o.globalAlpha = 1;

    // Цветовая температура сцены.
    l.globalCompositeOperation = "source-over";
    l.globalAlpha = 1;
    l.clearRect(0, 0, W, H);
    l.fillStyle = rgb(scene.tint);
    l.fillRect(0, 0, W, H);
    l.globalCompositeOperation = "destination-in";
    l.drawImage(src, 0, 0);

    o.globalCompositeOperation = "soft-light";
    o.globalAlpha = 0.2;
    o.drawImage(layer, 0, 0);
    o.globalAlpha = 1;

    // Контровой свет по краю со стороны источника.
    l.globalCompositeOperation = "source-over";
    l.clearRect(0, 0, W, H);
    const rim = l.createLinearGradient(hx, hy, hx - lx * W * 0.45, hy - ly * H * 0.45);
    rim.addColorStop(0, rgba(scene.hi, 0.75));
    rim.addColorStop(0.45, rgba(scene.hi, 0));
    rim.addColorStop(1, rgba(scene.hi, 0));
    l.fillStyle = rim;
    l.fillRect(0, 0, W, H);
    l.globalCompositeOperation = "destination-in";
    l.drawImage(src, 0, 0);

    o.globalCompositeOperation = "screen";
    o.globalAlpha = 0.28;
    o.drawImage(layer, 0, 0);

    o.globalAlpha = 1;
    o.globalCompositeOperation = "source-over";
    return out;
  }

  // Тени: мягкая направленная + контактная у основания.
  function drawShadows(ctx, scene, W, H) {
    const bb = state.bbox;
    if (!bb) return;
    const baseY = bb.y1;

    const dark = "rgb(" +
      Math.round(scene.tint[0] * 0.22) + "," +
      Math.round(scene.tint[1] * 0.22) + "," +
      Math.round(scene.tint[2] * 0.22) + ")";
    const sil = silhouette(state.cutout, dark);

    const cast = document.createElement("canvas");
    cast.width = W;
    cast.height = H;
    const cc = cast.getContext("2d");
    cc.filter = "blur(" + Math.max(10, W * 0.02) + "px)";
    cc.globalAlpha = 0.32;
    cc.drawImage(sil, scene.lx * W * 0.03, H * 0.012 + Math.max(0, scene.ly) * H * 0.015);
    ctx.drawImage(cast, 0, 0);

    const contact = document.createElement("canvas");
    contact.width = W;
    contact.height = H;
    const kc = contact.getContext("2d");
    kc.filter = "blur(" + Math.max(5, W * 0.008) + "px)";
    kc.drawImage(sil, 0, 0);
    kc.globalCompositeOperation = "destination-in";
    const fade = kc.createLinearGradient(0, baseY - H * 0.5, 0, baseY + H * 0.02);
    fade.addColorStop(0, "rgba(0,0,0,0)");
    fade.addColorStop(0.55, "rgba(0,0,0,.55)");
    fade.addColorStop(1, "rgba(0,0,0,1)");
    kc.fillStyle = fade;
    kc.fillRect(0, 0, W, H);

    ctx.save();
    ctx.globalAlpha = 0.45;
    ctx.drawImage(contact, 0, 0);
    ctx.restore();
  }

  function compose(bgKey, shadow, relight) {
    const W = state.cutout.width;
    const H = state.cutout.height;
    const canvas = document.createElement("canvas");
    canvas.width = W;
    canvas.height = H;
    const ctx = canvas.getContext("2d");

    const category = String(bgKey).split(":")[0];
    const photo = category === "blur";

    paintBackground(ctx, bgKey, W, H);

    const scene = photo ? null : analyzeScene(ctx, W, H);

    if (shadow && !photo) drawShadows(ctx, scene, W, H);

    const subject = relight && !photo ? lightSubject(state.cutout, scene) : state.cutout;

    if (shadow && photo) {
      ctx.save();
      ctx.shadowColor = "rgba(0,0,0,.35)";
      ctx.shadowBlur = Math.max(10, W * 0.02);
      ctx.shadowOffsetY = Math.max(3, H * 0.008);
      ctx.drawImage(subject, 0, 0);
      ctx.restore();
    }
    ctx.drawImage(subject, 0, 0);

    if (!photo && category !== "checker") paintVignette(ctx, W, H);

    return canvas;
  }

  /* ---------------- интерфейс каталога ---------------- */

  const CATS = [
    ["studio", "🎨 Студия"],
    ["gradient", "🌈 Градиенты"],
    ["color", "🎯 Цвета"],
    ["blur", "🌫 Размытие"],
    ["custom", "🖼 Свой"],
  ];

  const ITEMS = { studio: STUDIO, gradient: GRADIENTS, color: COLORS, blur: BLUR };

  function buildTabs() {
    tabsEl.innerHTML = "";
    CATS.forEach(([key, title]) => {
      const button = document.createElement("button");
      button.className = "tab" + (key === state.tab ? " active" : "");
      button.textContent = title;
      button.onclick = () => {
        state.tab = key;
        buildTabs();
        renderGrid();
      };
      tabsEl.appendChild(button);
    });
  }

  function makeTile(key, title, thumbCanvas) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "tile" + (state.bg === key ? " active" : "");

    const img = document.createElement("img");
    img.src = thumbCanvas.toDataURL("image/jpeg", 0.82);
    img.alt = title;
    button.appendChild(img);

    const label = document.createElement("span");
    label.className = "label";
    label.textContent = title;
    button.appendChild(label);

    button.onclick = () => pick(key);
    gridEl.appendChild(button);
  }

  function renderGrid() {
    gridEl.innerHTML = "";
    buildTabs();

    if (state.tab === "custom") {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "tile plus";
      button.innerHTML = "<span>＋</span><span>Загрузить фон</span>";
      button.onclick = () => customInput.click();
      gridEl.appendChild(button);
      if (state.customBg) {
        const tile = document.createElement("canvas");
        tile.width = 160;
        tile.height = 160;
        coverDraw(tile.getContext("2d"), state.customBg, 160, 160, 1);
        makeTile("custom:0", "Свой фон", tile);
      }
      return;
    }

    (ITEMS[state.tab] || []).forEach((item, index) => {
      const tile = document.createElement("canvas");
      tile.width = 160;
      tile.height = 160;
      paintBackground(tile.getContext("2d"), `${state.tab}:${index}`, 160, 160);
      makeTile(`${state.tab}:${index}`, item.title, tile);
    });
  }

  async function pick(key) {
    if (!state.cutout || state.busy) return;
    state.bg = key;
    renderGrid();
    loading(true, "Накладываю фон…", "Почти готово");
    await new Promise((r) => setTimeout(r, 30));
    try {
      const canvas = compose(key, shadowToggle.checked, relightToggle.checked);
      resultImg.src = canvas.toDataURL("image/jpeg", 0.93);
      state.resultCanvas = canvas;
      loading(false);
      show("result");
    } catch (error) {
      loading(false);
      toast("Не получилось наложить фон");
    }
  }

  /* ---------------- загрузка фото ---------------- */

  fileInput.addEventListener("change", async () => {
    const file = fileInput.files && fileInput.files[0];
    fileInput.value = "";
    if (!file) return;
    if (file.size > 25 * 1024 * 1024) return toast("Файл больше 25 МБ");

    try {
      const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
      state.bitmap = bitmap;
      state.cutout = null;
      state.customBg = null;
      show("editor");
      previewImg.src = "";
      renderGrid();

      const canvas = await cutout(bitmap);
      state.cutout = canvas;
      previewImg.src = canvas.toDataURL("image/png");
      loading(false);
      pick(state.bg);
    } catch (error) {
      loading(false);
      show("upload");
      toast(error && error.message ? error.message : "Не удалось обработать фото");
    }
  });

  customInput.addEventListener("change", async () => {
    const file = customInput.files && customInput.files[0];
    customInput.value = "";
    if (!file) return;
    try {
      state.customBg = await createImageBitmap(file, { imageOrientation: "from-image" });
      state.tab = "custom";
      renderGrid();
      pick("custom:0");
    } catch (error) {
      toast("Не удалось открыть картинку");
    }
  });

  shadowToggle.addEventListener("change", () => {
    if (state.cutout && state.bg) pick(state.bg);
  });

  relightToggle.addEventListener("change", () => {
    if (state.cutout && state.bg) pick(state.bg);
  });

  /* ---------------- сохранение ---------------- */

  let canShareFiles = false;
  try {
    canShareFiles =
      typeof navigator.canShare === "function" &&
      navigator.canShare({ files: [new File([new Blob()], "x.jpg", { type: "image/jpeg" })] });
  } catch (e) {
    canShareFiles = false;
  }
  if (canShareFiles) $("shareBtn").hidden = false;

  function canvasBlob(canvas, type, quality) {
    return new Promise((resolve) => canvas.toBlob(resolve, type, quality));
  }

  function saveBlob(blob, name) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = name;
    link.target = "_blank";
    link.rel = "noopener";
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }

  $("downloadBtn").onclick = async () => {
    if (!state.resultCanvas) return;
    const blob = await canvasBlob(state.resultCanvas, "image/jpeg", 0.95);
    saveBlob(blob, "result.jpg");
    toast("Если файл не сохранился — нажми «Поделиться»");
  };

  $("pngBtn").onclick = async () => {
    if (!state.cutout) return;
    const blob = await canvasBlob(state.cutout, "image/png");
    saveBlob(blob, "cutout.png");
  };

  $("shareBtn").onclick = async () => {
    if (!state.resultCanvas) return;
    try {
      const blob = await canvasBlob(state.resultCanvas, "image/jpeg", 0.95);
      const file = new File([blob], "result.jpg", { type: "image/jpeg" });
      await navigator.share({ files: [file], title: "Замена фона" });
    } catch (error) {
      if (error && error.name === "AbortError") return;
      toast("Не получилось поделиться — удерживай фото и сохрани");
    }
  };

  $("againBtn").onclick = () => show("editor");
  $("newBtn").onclick = reset;
  $("resetBtn").onclick = reset;

  function reset() {
    state.bitmap = null;
    state.cutout = null;
    state.bbox = null;
    state.customBg = null;
    state.resultCanvas = null;
    previewImg.src = "";
    resultImg.src = "";
    fileInput.value = "";
    show("upload");
  }

  buildTabs();
  renderGrid();

  // Кэш модели: после первого запуска приложение работает офлайн.
  if ("serviceWorker" in navigator) {
    window.addEventListener("load", () => {
      navigator.serviceWorker.register("sw.js").catch(() => {});
    });
  }

  // Тёплая загрузка модели, когда экран простаивает
  function preload() {
    loadModel().catch(() => {
      setBar(null);
      loading(false);
      toast("Не удалось загрузить нейросеть. Проверь интернет и обнови страницу.");
    });
  }
  if ("requestIdleCallback" in window) {
    requestIdleCallback(preload, { timeout: 4000 });
  } else {
    setTimeout(preload, 2500);
  }
})();
