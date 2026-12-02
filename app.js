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

  const SIZE = 1024;
  const MAX_SIDE = 2000;
  const state = { bitmap: null, cutout: null, bg: "studio:0", tab: "studio", busy: false };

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

    const mask = document.createElement("canvas");
    mask.width = SIZE;
    mask.height = SIZE;
    const mctx = mask.getContext("2d");
    const image = mctx.createImageData(SIZE, SIZE);
    const alpha = image.data;
    for (let i = 0; i < n; i++) {
      let v = logits[i];
      if (needsSigmoid) v = sigmoid(v);
      const a = Math.max(0, Math.min(255, Math.round(v * 255)));
      const p = i * 4;
      alpha[p] = 255;
      alpha[p + 1] = 255;
      alpha[p + 2] = 255;
      alpha[p + 3] = a;
    }
    mctx.putImageData(image, 0, 0);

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
    const ctx = canvas.getContext("2d");
    ctx.drawImage(bitmap, 0, 0, width, height);
    ctx.globalCompositeOperation = "destination-in";
    ctx.drawImage(mask, 0, 0, width, height);
    ctx.globalCompositeOperation = "source-over";

    return canvas;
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

    // виньетка
    const vignette = ctx.createRadialGradient(W / 2, H / 2, Math.min(W, H) * 0.25, W / 2, H / 2, Math.max(W, H) * 0.75);
    vignette.addColorStop(0, "rgba(0,0,0,0)");
    vignette.addColorStop(1, "rgba(0,0,0,.22)");
    ctx.fillStyle = vignette;
    ctx.fillRect(0, 0, W, H);
  }

  function compose(bgKey, shadow) {
    const W = state.cutout.width;
    const H = state.cutout.height;
    const canvas = document.createElement("canvas");
    canvas.width = W;
    canvas.height = H;
    const ctx = canvas.getContext("2d");

    paintBackground(ctx, bgKey, W, H);

    if (shadow) {
      ctx.save();
      ctx.shadowColor = "rgba(0,0,0,.4)";
      ctx.shadowBlur = Math.max(8, W * 0.03);
      ctx.shadowOffsetY = Math.max(3, H * 0.012);
      ctx.drawImage(state.cutout, 0, 0);
      ctx.restore();
    }
    ctx.drawImage(state.cutout, 0, 0);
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
      const canvas = compose(key, shadowToggle.checked);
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
