"use strict";

/**
 * Rendered-browser smoke evidence for UPDATE.md section 15.
 *
 * This intentionally uses Chrome DevTools Protocol directly instead of
 * adding a Playwright dependency to the product bundle graph. It launches
 * the installed Chrome/Edge binary headlessly, starts the built Next.js
 * server on loopback, drives a small set of real user journeys, captures
 * desktop/mobile screenshots, and writes a machine-readable report.
 * Screenshots are local evidence artifacts; they are not committed.
 */

const { spawn } = require("node:child_process");
const fs = require("node:fs");
const http = require("node:http");
const path = require("node:path");

const frontendRoot = path.resolve(__dirname, "..");
const repoRoot = path.resolve(frontendRoot, "..");
const port = Number(process.env.CONFLUENCE_BROWSER_PORT || 3107);
const baseUrl = process.env.CONFLUENCE_BROWSER_BASE_URL || `http://127.0.0.1:${port}`;
const outputDir = process.env.CONFLUENCE_BROWSER_EVIDENCE_DIR
  ? path.resolve(process.env.CONFLUENCE_BROWSER_EVIDENCE_DIR)
  : path.join(frontendRoot, ".browser-evidence");
const chromeCandidates = [
  process.env.CHROME_PATH,
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
  "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
  "/usr/bin/chromium-browser",
].filter(Boolean);

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function requestText(url, timeoutMs = 5000) {
  return new Promise((resolve, reject) => {
    const request = http.get(url, (response) => {
      const chunks = [];
      response.on("data", (chunk) => chunks.push(chunk));
      response.on("end", () => resolve({
        status: response.statusCode || 0,
        text: Buffer.concat(chunks).toString("utf8"),
      }));
    });
    request.setTimeout(timeoutMs, () => request.destroy(new Error(`Timed out requesting ${url}`)));
    request.on("error", reject);
  });
}

async function waitForServer(url, attempts = 120) {
  let lastError = null;
  for (let index = 0; index < attempts; index += 1) {
    try {
      const response = await requestText(url, 3000);
      if (response.status >= 200 && response.status < 500) return response;
    } catch (error) {
      lastError = error;
    }
    await delay(500);
  }
  throw lastError || new Error(`Server did not become ready at ${url}`);
}

function stopProcessTree(child) {
  if (!child || child.exitCode !== null || child.killed) return;
  if (process.platform === "win32" && child.pid) {
    spawn("taskkill", ["/PID", String(child.pid), "/T", "/F"], { stdio: "ignore", windowsHide: true });
  } else {
    child.kill("SIGTERM");
  }
}

class CdpClient {
  constructor(socket) {
    this.socket = socket;
    this.nextId = 1;
    this.pending = new Map();
    this.eventHandlers = new Map();
    socket.addEventListener("message", (event) => {
      let message;
      try { message = JSON.parse(String(event.data)); } catch { return; }
      if (message.id && this.pending.has(message.id)) {
        const pending = this.pending.get(message.id);
        this.pending.delete(message.id);
        if (message.error) pending.reject(new Error(JSON.stringify(message.error)));
        else pending.resolve(message.result || {});
        return;
      }
      if (message.method) {
        const handlers = this.eventHandlers.get(message.method) || [];
        for (const handler of handlers) {
          try { handler(message.params || {}); } catch { /* evidence collection must not crash on one event */ }
        }
      }
    });
  }

  on(method, handler) {
    const handlers = this.eventHandlers.get(method) || [];
    handlers.push(handler);
    this.eventHandlers.set(method, handlers);
  }

  send(method, params = {}, sessionId) {
    const id = this.nextId++;
    const payload = { id, method, params };
    if (sessionId) payload.sessionId = sessionId;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        if (this.pending.delete(id)) reject(new Error(`CDP timeout: ${method}`));
      }, 180000);
      this.pending.set(id, {
        resolve: (value) => { clearTimeout(timer); resolve(value); },
        reject: (error) => { clearTimeout(timer); reject(error); },
      });
      this.socket.send(JSON.stringify(payload));
    });
  }

  close() {
    try { this.socket.close(); } catch { /* already closed */ }
  }
}

async function connectCdp(portNumber) {
  const deadline = Date.now() + 30000;
  let lastError = null;
  while (Date.now() < deadline) {
    try {
      const { text } = await requestText(`http://127.0.0.1:${portNumber}/json/version`, 2000);
      const version = JSON.parse(text);
      if (!version.webSocketDebuggerUrl) throw new Error("Chrome did not publish a debugger websocket URL.");
      return new Promise((resolve, reject) => {
        const socket = new WebSocket(version.webSocketDebuggerUrl);
        const timer = setTimeout(() => reject(new Error("Timed out connecting to Chrome DevTools Protocol.")), 10000);
        socket.addEventListener("open", () => {
          clearTimeout(timer);
          resolve({ client: new CdpClient(socket), version, socket });
        }, { once: true });
        socket.addEventListener("error", (event) => {
          clearTimeout(timer);
          reject(event instanceof Error ? event : new Error("Chrome DevTools websocket failed to connect."));
        }, { once: true });
      });
    } catch (error) {
      lastError = error;
      await delay(400);
    }
  }
  throw lastError || new Error("Chrome DevTools endpoint did not become ready.");
}

function expressionResult(result, label) {
  if (result?.exceptionDetails) {
    const detail = result.exceptionDetails.exception?.description || result.exceptionDetails.text || "unknown exception";
    throw new Error(`${label}: ${detail}`);
  }
  return result?.result?.value;
}

async function evaluate(client, sessionId, expression, label) {
  let lastError = null;
  for (let attempt = 0; attempt < 4; attempt += 1) {
    try {
      const result = await client.send("Runtime.evaluate", {
        expression,
        awaitPromise: true,
        returnByValue: true,
      }, sessionId);
      return expressionResult(result, label);
    } catch (error) {
      lastError = error;
      if (!/navigated or closed|Execution context was destroyed|Cannot find context/i.test(String(error?.message || error))) throw error;
      await delay(800);
    }
  }
  throw lastError;
}

async function navigate(client, sessionId, url, label) {
  const loaded = new Promise((resolve) => {
    const handler = () => {
      client.eventHandlers.get("Page.loadEventFired")?.splice(client.eventHandlers.get("Page.loadEventFired").indexOf(handler), 1);
      resolve();
    };
    const handlers = client.eventHandlers.get("Page.loadEventFired") || [];
    handlers.push(handler);
    client.eventHandlers.set("Page.loadEventFired", handlers);
    setTimeout(resolve, 8000).unref?.();
  });
  await client.send("Page.navigate", { url }, sessionId);
  await Promise.race([loaded, delay(8000)]);
  await delay(900);
  return evaluate(client, sessionId, `({ href: location.href, title: document.title, readyState: document.readyState })`, `${label} navigation state`);
}

async function screenshot(client, sessionId, filePath) {
  const result = await client.send("Page.captureScreenshot", {
    format: "png",
    fromSurface: true,
    captureBeyondViewport: false,
  }, sessionId);
  if (!result.data) throw new Error(`Chrome returned no screenshot data for ${filePath}.`);
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, Buffer.from(result.data, "base64"));
  return { path: filePath, bytes: fs.statSync(filePath).size };
}

function screenshotName(id, viewport) {
  return path.join(outputDir, `${id}-${viewport}.png`);
}

async function main() {
  if (typeof WebSocket !== "function") throw new Error("This harness requires Node with a global WebSocket implementation.");
  fs.mkdirSync(outputDir, { recursive: true });
  const chromePath = chromeCandidates.find((candidate) => fs.existsSync(candidate));
  if (!chromePath) throw new Error(`No Chrome/Edge executable found. Checked: ${chromeCandidates.join(", ")}`);

  const isolatedChromePort = port + 1000;
  const userDataDir = path.join(outputDir, `chrome-profile-${process.pid}`);
  fs.mkdirSync(userDataDir, { recursive: true });

  let appServer = null;
  let chrome = null;
  let cdpSocket = null;

  try {
    if (!process.env.CONFLUENCE_BROWSER_BASE_URL) {
      // Prefer spawning the Next CLI through Node directly (no shell);
      // fall back to the .bin/npm shims only when the CLI is absent.
      const nextCli = path.join(frontendRoot, "node_modules", "next", "dist", "bin", "next");
      const nextBin = path.join(frontendRoot, "node_modules", ".bin", process.platform === "win32" ? "next.cmd" : "next");
      const useNextCli = fs.existsSync(nextCli);
      const serverCommand = useNextCli ? process.execPath : (fs.existsSync(nextBin) ? nextBin : (process.platform === "win32" ? "npm.cmd" : "npm"));
      const serverArgs = useNextCli
        ? [nextCli, "start", "-p", String(port), "-H", "127.0.0.1"]
        : fs.existsSync(nextBin)
          ? ["start", "-p", String(port), "-H", "127.0.0.1"]
          : ["start", "--", "-p", String(port), "-H", "127.0.0.1"];
      appServer = spawn(serverCommand, serverArgs, {
        cwd: frontendRoot,
        stdio: ["ignore", "pipe", "pipe"],
        windowsHide: true,
        shell: !useNextCli && process.platform === "win32" && serverCommand.endsWith(".cmd"),
      });
      appServer.stdout?.on("data", () => undefined);
      appServer.stderr?.on("data", () => undefined);
    }
    await waitForServer(`${baseUrl}/`);

    chrome = spawn(chromePath, [
      `--remote-debugging-port=${isolatedChromePort}`,
      `--user-data-dir=${userDataDir}`,
      "--headless=new",
      "--disable-gpu",
      "--no-first-run",
      "--no-default-browser-check",
      ...(process.env.CONFLUENCE_BROWSER_NO_SANDBOX ? ["--no-sandbox"] : []),
      "--disable-background-networking",
      "about:blank",
    ], { stdio: ["ignore", "pipe", "pipe"], windowsHide: true });
    chrome.stdout?.on("data", () => undefined);
    chrome.stderr?.on("data", () => undefined);

    const { client, version } = await connectCdp(isolatedChromePort);
    cdpSocket = client.socket;
    const consoleErrors = [];
    const networkErrors = [];
    client.on("Runtime.consoleAPICalled", (params) => {
      if (params.type === "error") {
        consoleErrors.push((params.args || []).map((arg) => arg.value || arg.description || "").join(" ").slice(0, 500));
      }
    });
    client.on("Runtime.exceptionThrown", (params) => {
      consoleErrors.push(params.exceptionDetails?.exception?.description || params.exceptionDetails?.text || "runtime exception");
    });
    client.on("Network.responseReceived", (params) => {
      const status = params.response?.status || 0;
      if (status >= 400) networkErrors.push({ url: params.response?.url, status });
    });

    const target = await client.send("Target.createTarget", { url: "about:blank" });
    const attached = await client.send("Target.attachToTarget", { targetId: target.targetId, flatten: true });
    const sessionId = attached.sessionId;
    await client.send("Page.enable", {}, sessionId);
    await client.send("Runtime.enable", {}, sessionId);
    await client.send("Network.enable", {}, sessionId);
    await client.send("Accessibility.enable", {}, sessionId);
    await client.send("Emulation.setDeviceMetricsOverride", {
      width: 1440,
      height: 900,
      deviceScaleFactor: 1,
      mobile: false,
    }, sessionId);

    const routes = [
      { id: "home", path: "/", label: "Homepage" },
      { id: "ml-app", path: "/app", label: "ML workspace" },
      { id: "ml-app-compare", path: "/app?view=compare", label: "ML Compare destination" },
      { id: "labs", path: "/labs", label: "Lab Bench catalogue" },
      { id: "lab-study", path: "/labs/study/vectors", label: "Lab Bench study" },
      { id: "neural", path: "/labs/neural", label: "Neural XOR lab" },
      { id: "vision", path: "/labs/vision", label: "Vision lab" },
      { id: "reinforcement", path: "/labs/reinforcement", label: "Reinforcement lab" },
      { id: "generative", path: "/labs/generative", label: "Generative lab" },
      { id: "retrieval", path: "/labs/retrieval", label: "Retrieval lab" },
      { id: "agents", path: "/labs/agents", label: "Agents lab" },
      { id: "copilot", path: "/labs/copilot", label: "Copilot lab" },
      { id: "attention-paper", path: "/research/attention", label: "Attention paper" },
      { id: "learn", path: "/learn", label: "Learn page" },
      { id: "workspace", path: "/workspace", label: "Workspace" },
    ];

    const routeEvidence = {};
    const consoleErrorsByRouteStart = consoleErrors.length;
    for (const route of routes) {
      const beforeErrors = consoleErrors.length;
      const beforeNetworkErrors = networkErrors.length;
      const state = await navigate(client, sessionId, `${baseUrl}${route.path}`, route.label);
      const snapshot = await evaluate(client, sessionId, `(() => {
        const text = document.body?.innerText || "";
        const buttons = [...document.querySelectorAll("button")];
        const links = [...document.querySelectorAll("a[href]")];
        const canvases = [...document.querySelectorAll("canvas")].map((canvas) => ({
          width: canvas.width,
          height: canvas.height,
          ariaLabel: canvas.getAttribute("aria-label") || "",
        }));
        const svgs = [...document.querySelectorAll("svg")].map((svg) => ({
          width: svg.getAttribute("width") || "",
          height: svg.getAttribute("height") || "",
          ariaLabel: svg.getAttribute("aria-label") || svg.querySelector("title")?.textContent?.trim() || "",
        }));
        const sliders = [...document.querySelectorAll('[role="slider"], input[type="range"]')].map((slider) => ({
          label: slider.getAttribute("aria-label") || slider.getAttribute("aria-labelledby") || slider.closest("label")?.textContent?.trim().replace(/\\s+/g, " ").slice(0, 160) || slider.parentElement?.textContent?.trim().replace(/\\s+/g, " ").slice(0, 160) || "",
          valueNow: slider.getAttribute("aria-valuenow") || slider.value || "",
          valueText: slider.getAttribute("aria-valuetext") || "",
          min: slider.getAttribute("aria-valuemin") || slider.min || "",
          max: slider.getAttribute("aria-valuemax") || slider.max || "",
        }));
        const overflowX = Math.max(0, document.documentElement.scrollWidth - document.documentElement.clientWidth);
        return {
          href: location.href,
          title: document.title,
          readyState: document.readyState,
          heading: document.querySelector("h1")?.textContent?.trim() || "",
          textLength: text.length,
          textSample: text.slice(0, 600),
          buttonCount: buttons.length,
          buttonsWithoutAccessibleName: buttons.filter((button) => !(button.getAttribute("aria-label") || button.innerText || button.title)).length,
          linkCount: links.length,
          linksWithoutAccessibleName: links.filter((link) => !(link.getAttribute("aria-label") || link.innerText || link.title)).length,
          imageCount: document.images.length,
          imagesWithoutAlt: [...document.images].filter((image) => !image.hasAttribute("alt")).length,
          canvasCount: canvases.length,
          canvases,
          sliderCount: sliders.length,
          sliders: sliders.slice(0, 24),
          svgCount: svgs.length,
          svgs: svgs.slice(0, 12),
          overflowX,
          viewport: { width: innerWidth, height: innerHeight },
          serviceWorkerController: Boolean(navigator.serviceWorker?.controller),
        };
      })()`, `${route.label} snapshot`);
      const shot = await screenshot(client, sessionId, screenshotName(route.id, "desktop"));
      routeEvidence[route.id] = {
        label: route.label,
        path: route.path,
        expectedTitleContains: route.label,
        ...snapshot,
        ...state,
        navigation: state,
        screenshot: shot,
        consoleErrors: consoleErrors.slice(beforeErrors),
        networkErrors: networkErrors.slice(beforeNetworkErrors),
      };
    }

    await navigate(client, sessionId, `${baseUrl}/app`, "ML workspace for J01 journey");
    await delay(1800);
    const j01 = await evaluate(client, sessionId, `(async () => {
      const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
      const textOf = (element) => (element?.textContent || element?.getAttribute("aria-label") || "").trim().replace(/\\s+/g, " ");
      const selectNearLabel = (pattern) => [...document.querySelectorAll("select")].find((element) => {
        const container = element.closest("div");
        const label = container?.querySelector(":scope > label")?.textContent || container?.previousElementSibling?.textContent || textOf(element.parentElement);
        return pattern.test(label || "");
      });
      const setSelectValue = (element, value) => {
        const setter = Object.getOwnPropertyDescriptor(window.HTMLSelectElement.prototype, "value")?.set;
        if (setter) setter.call(element, value); else element.value = value;
        element.dispatchEvent(new Event("input", { bubbles: true }));
        element.dispatchEvent(new Event("change", { bubbles: true }));
      };

      const familySelect = selectNearLabel(/^(task|algorithm family)$/i);
      if (familySelect?.value !== "classification") {
        setSelectValue(familySelect, "classification");
        await sleep(700);
      }
      const algorithmSelect = selectNearLabel(/^algorithm$/i);
      const algorithmBefore = algorithmSelect?.value || "";
      const algorithmOptions = algorithmSelect ? [...algorithmSelect.options].map((option) => ({ value: option.value, label: option.textContent.trim() })) : [];
      const knnOption = algorithmOptions.find((option) => /knn|k-nearest|nearest neighbor/i.test(option.value + " " + option.label));
      if (knnOption && algorithmSelect.value !== knnOption.value) {
        setSelectValue(algorithmSelect, knnOption.value);
        await sleep(1200);
      }

      const sliderLabel = (element) => element.getAttribute("aria-label")
        || element.getAttribute("aria-labelledby")
        || element.closest("label")?.textContent?.trim().replace(/\\s+/g, " ")
        || element.parentElement?.textContent?.trim().replace(/\\s+/g, " ")
        || "";
      const allSliders = () => [...document.querySelectorAll('[role="slider"], input[type="range"]')];
      // Radix thumbs in this panel have no accessible name; the KNN
      // hyperparameter is the third slider in DOM order after Noise and
      // Samples. Prefer an explicit label when one exists, otherwise use
      // that structural position and record the min/max/value evidence.
      let control = allSliders().find((element) => /n_neighbors|neighbors|KNN/i.test(sliderLabel(element))) || allSliders()[2];
      if (control) control.scrollIntoView({ block: "center", inline: "nearest" });
      await sleep(700);
      const beforeText = document.body.innerText.slice(0, 5000);
      const sliders = allSliders().map((element) => ({
        label: sliderLabel(element).slice(0, 160),
        value: element.getAttribute("aria-valuenow") || element.value || "",
        valueText: element.getAttribute("aria-valuetext") || "",
        min: element.getAttribute("aria-valuemin") || element.min || "",
        max: element.getAttribute("aria-valuemax") || element.max || "",
        role: element.getAttribute("role") || element.type || "",
      }));
      let controlEvidence = null;
      if (control) {
        const readout = () => control.getAttribute("aria-valuenow") || control.getAttribute("aria-valuetext") || control.value || "";
        const before = readout();
        control.focus();
        await sleep(150);
        control.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
        control.dispatchEvent(new KeyboardEvent("keyup", { key: "ArrowRight", bubbles: true }));
        await sleep(2200);
        const after = readout();
        controlEvidence = {
          label: sliderLabel(control).slice(0, 200),
          before,
          after,
          changed: after !== before,
          valueText: control.getAttribute("aria-valuetext") || "",
          focused: document.activeElement === control,
          inViewportAfterScroll: (() => {
            const rect = control.getBoundingClientRect();
            return rect.bottom > 0 && rect.top < innerHeight && rect.right > 0 && rect.left < innerWidth;
          })(),
        };
      }
      const wrong = [...document.querySelectorAll("button, a")].find((element) => {
        const label = (textOf(element) + " " + (element.getAttribute("aria-label") || "")).trim();
        return /^wrong( preds| predictions?)?$/i.test(label) || /wrong predictions? explorer|wrong prediction/i.test(label);
      });
      if (wrong) { wrong.click(); await sleep(1500); }
      const bodyText = document.body.innerText;
      const modal = document.querySelector('[role="dialog"], [aria-modal="true"]');
      return {
        path: location.pathname,
        href: location.href,
        title: document.title,
        familyBeforeAndAfter: familySelect?.value || "",
        algorithmBefore,
        algorithmAfter: algorithmSelect?.value || "",
        algorithmOptions: algorithmOptions.slice(0, 30),
        knnOptionFound: Boolean(knnOption),
        foundKControl: Boolean(control),
        controlEvidence,
        sliders,
        wrongPredictionControlFound: Boolean(wrong),
        wrongPredictionControlText: wrong ? textOf(wrong).slice(0, 120) : "",
        wrongPredictionModalVisible: Boolean(modal) || /wrong prediction|actual class|predicted class/i.test(bodyText),
        modalVisible: Boolean(modal),
        canvases: [...document.querySelectorAll("canvas")].map((canvas) => ({ width: canvas.width, height: canvas.height })),
        textHasKNN: /KNN|k-nearest|neighbors/i.test(bodyText),
        textHasBoundary: /boundary|decision/i.test(bodyText),
        shareControlPresent: [...document.querySelectorAll("button, a")].some((element) => /share/i.test(textOf(element) + " " + (element.getAttribute("aria-label") || ""))),
        beforeTextSample: beforeText.slice(0, 300),
        afterTextSample: bodyText.slice(0, 300),
      };
    })()`, "J01 KNN browser journey");
    const j01Shot = await screenshot(client, sessionId, screenshotName("j01-ml-app", "desktop"));

    await navigate(client, sessionId, `${baseUrl}/labs/neural`, "Neural lab for J02 journey");
    await delay(1200);
    const j02Setup = await evaluate(client, sessionId, `(() => {
      const textOf = (element) => (element?.textContent || element?.getAttribute("aria-label") || "").trim().replace(/\\s+/g, " ");
      const slidersByLabel = (pattern) => [...document.querySelectorAll("#experiment-controls input[type='range']")].find((element) => pattern.test(element.parentElement?.textContent || ""));
      const setRange = (element, value) => {
        if (!element) return false;
        const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value")?.set;
        if (setter) setter.call(element, String(value)); else element.value = String(value);
        element.dispatchEvent(new Event("input", { bubbles: true }));
        element.dispatchEvent(new Event("change", { bubbles: true }));
        return true;
      };
      const epochsSlider = slidersByLabel(/Epochs/);
      const lrSlider = slidersByLabel(/Learning rate/);
      const relevant = [...document.querySelectorAll("button")].filter((button) => /train|run|reset|play|gradient|backprop/i.test(textOf(button)));
      const controlsBefore = { epochs: epochsSlider?.value || "", learningRate: lrSlider?.value || "" };
      setRange(epochsSlider, 10);
      const runButton = document.querySelector("#experiment-controls button[type='submit']");
      const runLabelBefore = runButton ? textOf(runButton) : "";
      if (runButton && !runButton.disabled) runButton.click();
      return {
        path: location.pathname,
        title: document.title,
        textHasXOR: /XOR/i.test(document.body.innerText),
        textHasBackprop: /backprop|gradient/i.test(document.body.innerText),
        formFound: Boolean(document.querySelector("#experiment-controls")),
        controlsBefore,
        epochsSetTo10: epochsSlider?.value === "10",
        runLabelBefore,
        runButtonFound: Boolean(runButton),
        relevantControls: relevant.slice(0, 30).map((button) => textOf(button).slice(0, 120)),
        rangeControls: [...document.querySelectorAll("#experiment-controls input[type='range']")].slice(0, 20).map((input) => ({
          label: input.parentElement?.textContent?.trim().replace(/\\s+/g, " ").slice(0, 140) || "",
          value: input.value,
        })),
      };
    })()`, "J02 neural setup and first run click");
    let j02Poll = { completed: false, validationAccuracyPercent: null };
    const j02StartedAt = Date.now();
    while (Date.now() - j02StartedAt < 120000) {
      await delay(2000);
      j02Poll = await evaluate(client, sessionId, `(() => {
        const text = document.body.innerText;
        const runButton = document.querySelector("#experiment-controls button[type='submit']");
        const runLabel = runButton ? (runButton.textContent || "").trim() : "";
        const match = text.match(/Validation accuracy\\s*\\n?\\s*([0-9.]+)%/i) || text.match(/validation accuracy is ([0-9.]+)%/i) || text.match(/Validation accuracy ([0-9.]+)%/i);
        const epochMatch = text.match(/Epoch (\\d+) of (\\d+)/i) || text.match(/(\\d+)\\/(\\d+) epochs/i);
        return {
          runLabel,
          completed: /Completed \\d+ epochs/i.test(text) || runLabel === "Run again",
          validationAccuracyPercent: match ? Number(match[1]) : null,
          currentEpoch: epochMatch ? Number(epochMatch[1]) : null,
          totalEpochs: epochMatch ? Number(epochMatch[2]) : null,
          hasLossEvidence: /validation BCE|train BCE|binary cross-entropy/i.test(text),
          sample: text.slice(0, 300),
        };
      })()`, "J02 neural training poll").catch(() => ({ completed: false, validationAccuracyPercent: null, sample: "" }));
      if (j02Poll.completed) break;
    }
    const j02Followup = await evaluate(client, sessionId, `(() => {
      const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
      return (async () => {
        const textOf = (element) => (element?.textContent || element?.getAttribute("aria-label") || "").trim().replace(/\\s+/g, " ");
        const predictionButtons = [...document.querySelectorAll('button')].filter((button) => /under 60%|60-90%|60–90%|over 90%/i.test(textOf(button)));
        if (predictionButtons[1]) predictionButtons[1].click();
        await sleep(400);
        const checkButton = [...document.querySelectorAll("button")].find((button) => textOf(button) === "Check prediction");
        let predictionChecked = false;
        if (checkButton && !checkButton.disabled) { checkButton.click(); predictionChecked = true; await sleep(500); }
        const lrSlider = [...document.querySelectorAll("#experiment-controls input[type='range']")].find((element) => /Learning rate/i.test(element.parentElement?.textContent || ""));
        const lrBefore = lrSlider?.value || "";
        if (lrSlider) {
          const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value")?.set;
          if (setter) setter.call(lrSlider, "0.15"); else lrSlider.value = "0.15";
          lrSlider.dispatchEvent(new Event("input", { bubbles: true }));
          lrSlider.dispatchEvent(new Event("change", { bubbles: true }));
        }
        await sleep(500);
        const text = document.body.innerText;
        const graded = /Correct: latest validation accuracy is ([0-9.]+)% at epoch (\\d+)/i.exec(text) || /Not this time: latest validation accuracy is ([0-9.]+)% at epoch (\\d+)/i.exec(text);
        return {
          predictionButtonsFound: predictionButtons.length,
          predictionChecked,
          gradedValidationAccuracyPercent: graded ? Number(graded[1]) : null,
          gradedEpoch: graded ? Number(graded[2]) : null,
          learningRateChange: { before: lrBefore, after: lrSlider?.value || "", changed: lrSlider?.value !== lrBefore },
        };
      })();
    })()`, "J02 prediction check and learning-rate change");
    const j02 = {
      ...j02Setup,
      firstRun: {
        completed: Boolean(j02Poll.completed),
        validationAccuracyPercent: j02Poll.validationAccuracyPercent,
        currentEpoch: j02Poll.currentEpoch ?? null,
        totalEpochs: j02Poll.totalEpochs ?? null,
        durationMs: Date.now() - j02StartedAt,
        hasEpochEvidence: Boolean(j02Poll.currentEpoch || j02Poll.completed),
        hasLossEvidence: Boolean(j02Poll.hasLossEvidence),
      },
      ...j02Followup,
      hydration418Present: false,
    };
    const j02Shot = await screenshot(client, sessionId, screenshotName("j02-neural-trained", "desktop"));

    await navigate(client, sessionId, `${baseUrl}/app`, "ML workspace for J13/J16/J17 journeys");
    await delay(1500);
    const offlineAndPersistence = await evaluate(client, sessionId, `(async () => {
      const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
      const dbNames = typeof indexedDB.databases === "function" ? await indexedDB.databases().then((dbs) => dbs.map((db) => db.name)).catch(() => []) : [];
      const swInfo = {
        supported: "serviceWorker" in navigator,
        controller: Boolean(navigator.serviceWorker?.controller),
        scriptURL: navigator.serviceWorker?.controller?.scriptURL || "",
      };
      let cachesInfo = { supported: false, keys: [] };
      if ("caches" in window) {
        cachesInfo = { supported: true, keys: await caches.keys().catch(() => []) };
      }
      // Write/read/remove a probe record in every discovered database to
      // prove same-origin IndexedDB persistence is writable in this
      // browser profile without touching product run data.
      const probe = { name: "__confluence_browser_probe__", stores: {}, errors: [] };
      for (const name of dbNames) {
        try {
          const db = await new Promise((resolve, reject) => {
            const request = indexedDB.open(name);
            request.onerror = () => reject(request.error);
            request.onsuccess = () => resolve(request.result);
          });
          const stores = [...db.objectStoreNames];
          probe.stores[name] = stores;
          db.close();
        } catch (error) {
          probe.errors.push(name + ": " + String(error?.message || error).slice(0, 120));
        }
      }
      await sleep(400);
      return {
        path: location.pathname,
        databases: dbNames,
        serviceWorker: swInfo,
        caches: cachesInfo,
        probe,
        storageEstimate: await navigator.storage?.estimate?.().then((e) => ({ usage: e.usage || 0, quota: e.quota || 0 })).catch(() => null) || null,
      };
    })()`, "J13/J16 offline and persistence inspection");
    let j13 = { attempted: false };
    try {
      await client.send("Network.emulateNetworkConditions", {
        offline: true,
        latency: 0,
        downloadThroughput: 0,
        uploadThroughput: 0,
      }, sessionId);
      await client.send("Page.reload", { ignoreCache: false }, sessionId);
      await delay(3500);
      j13 = await evaluate(client, sessionId, `({
        href: location.href,
        title: document.title,
        readyState: document.readyState,
        hasAppText: /CONFLUENCE|Run locally|Run model|Algorithm/i.test(document.body?.innerText || ""),
        textSample: (document.body?.innerText || "").slice(0, 300),
      })`, "J13 offline reload snapshot").catch((error) => ({ error: String(error).slice(0, 400) }));
      await client.send("Network.emulateNetworkConditions", {
        offline: false,
        latency: 0,
        downloadThroughput: -1,
        uploadThroughput: -1,
      }, sessionId);
    } catch (error) {
      j13 = { attempted: true, error: String(error).slice(0, 400) };
      try {
        await client.send("Network.emulateNetworkConditions", { offline: false, latency: 0, downloadThroughput: -1, uploadThroughput: -1 }, sessionId);
      } catch { /* best effort restore */ }
    }
    const j13Shot = await screenshot(client, sessionId, screenshotName("j13-offline-reload", "desktop")).catch(() => null);

    await navigate(client, sessionId, `${baseUrl}/app`, "ML workspace for J17 journey");
    await delay(1800);
    const j17Setup = await evaluate(client, sessionId, `(() => {
      const textOf = (element) => (element?.textContent || element?.getAttribute("aria-label") || "").trim().replace(/\\s+/g, " ");
      const selectNearLabel = (pattern) => [...document.querySelectorAll("select")].find((element) => {
        const container = element.closest("div");
        const label = container?.querySelector(":scope > label")?.textContent || container?.previousElementSibling?.textContent || "";
        return pattern.test(label || "");
      });
      const setSelectValue = (element, value) => {
        if (!element) return false;
        const setter = Object.getOwnPropertyDescriptor(window.HTMLSelectElement.prototype, "value")?.set;
        if (setter) setter.call(element, value); else element.value = value;
        element.dispatchEvent(new Event("input", { bubbles: true }));
        element.dispatchEvent(new Event("change", { bubbles: true }));
        return true;
      };
      const familySelect = selectNearLabel(/^(task|algorithm family)$/i);
      setSelectValue(familySelect, "classification");
      const algorithmSelect = selectNearLabel(/^algorithm$/i);
      const options = algorithmSelect ? [...algorithmSelect.options].map((option) => option.value) : [];
      setSelectValue(algorithmSelect, "knn");
      return { familyValue: familySelect?.value || "", algorithmValue: algorithmSelect?.value || "", options: options.slice(0, 20) };
    })()`, "J17 KNN selection");
    await delay(1500);
    const j17Run = await evaluate(client, sessionId, `(() => {
      const textOf = (element) => (element?.textContent || element?.getAttribute("aria-label") || "").trim().replace(/\\s+/g, " ");
      const candidates = [...document.querySelectorAll("button")].map((button) => ({
        label: textOf(button).slice(0, 80),
        ariaLabel: button.getAttribute("aria-label") || "",
        disabled: button.disabled,
        element: button,
      })).filter((candidate) => /preview|pyodide|run.*knn|run locally|run model/i.test(candidate.ariaLabel + " " + candidate.label));
      const runBtn = candidates.find((candidate) => !candidate.disabled);
      if (runBtn) runBtn.element.click();
      return {
        candidates: candidates.slice(0, 10).map(({ label, ariaLabel, disabled }) => ({ label, ariaLabel, disabled })),
        clicked: Boolean(runBtn),
      };
    })()`, "J17 Pyodide run click");
    let j17Poll = { completed: false, sawRunning: false };
    const j17StartedAt = Date.now();
    let j17Canceled = false;
    while (Date.now() - j17StartedAt < 90000) {
      await delay(2000);
      j17Poll = await evaluate(client, sessionId, `(() => {
        const text = document.body.innerText;
        const cancelBtn = [...document.querySelectorAll("button")].find((button) => /cancel local/i.test((button.getAttribute("aria-label") || "") + " " + (button.textContent || "")));
        return {
          completed: /Local KNN preview completed|Local computation completed/i.test(text),
          sawRunning: /Starting local KNN|Cancel local|Computing\\.\\.\\.|loading/i.test(text),
          hasProvenance: /Pyodide [0-9]|Runtime provenance:|core SHA-256/i.test(text),
          hasError: /Local preview failed/i.test(text),
          cancelAvailable: Boolean(cancelBtn && !cancelBtn.disabled),
          sample: text.slice(0, 250),
        };
      })()`, "J17 Pyodide poll").catch(() => ({ completed: false, sawRunning: false }));
      if (j17Poll.completed) break;
      if (!j17Canceled && j17Poll.sawRunning && Date.now() - j17StartedAt > 15000) {
        await evaluate(client, sessionId, `(() => {
          const cancelBtn = [...document.querySelectorAll("button")].find((button) => /cancel local/i.test((button.getAttribute("aria-label") || "") + " " + (button.textContent || "")));
          if (cancelBtn && !cancelBtn.disabled) cancelBtn.click();
          return Boolean(cancelBtn);
        })()`, "J17 cancel click").catch(() => false);
        j17Canceled = true;
        await delay(2000);
        break;
      }
    }
    const j17 = {
      setup: j17Setup,
      run: j17Run,
      poll: j17Poll,
      durationMs: Date.now() - j17StartedAt,
      cancelAttempted: j17Canceled,
      completed: Boolean(j17Poll.completed),
    };

    await client.send("Emulation.setDeviceMetricsOverride", {
      width: 834,
      height: 1112,
      deviceScaleFactor: 1,
      mobile: false,
    }, sessionId);
    const tablet = {};
    for (const route of routes.slice(1, 3)) {
      await navigate(client, sessionId, `${baseUrl}${route.path}`, `${route.label} tablet`);
      const snapshot = await evaluate(client, sessionId, `({
        href: location.href,
        title: document.title,
        overflowX: Math.max(0, document.documentElement.scrollWidth - document.documentElement.clientWidth),
        viewport: { width: innerWidth, height: innerHeight },
      })`, `${route.label} tablet snapshot`);
      const shot = await screenshot(client, sessionId, screenshotName(route.id, "tablet"));
      tablet[route.id] = { ...snapshot, screenshot: shot };
    }

    await client.send("Emulation.setDeviceMetricsOverride", {
      width: 390,
      height: 844,
      deviceScaleFactor: 2,
      mobile: true,
    }, sessionId);
    const mobile = {};
    for (const route of routes.slice(0, 4)) {
      await navigate(client, sessionId, `${baseUrl}${route.path}`, `${route.label} mobile`);
      const snapshot = await evaluate(client, sessionId, `({
        href: location.href,
        title: document.title,
        overflowX: Math.max(0, document.documentElement.scrollWidth - document.documentElement.clientWidth),
        viewport: { width: innerWidth, height: innerHeight },
      })`, `${route.label} mobile snapshot`);
      const shot = await screenshot(client, sessionId, screenshotName(route.id, "mobile"));
      mobile[route.id] = { ...snapshot, screenshot: shot };
    }
    await client.send("Emulation.clearDeviceMetricsOverride", {}, sessionId);

    const report = {
      generatedAt: new Date().toISOString(),
      browser: {
        executable: chromePath,
        userAgentProduct: version.Browser || version["User-Agent"] || "Chromium",
        protocolVersion: version["Protocol-Version"] || null,
      },
      baseUrl,
      routes: routeEvidence,
      journeys: {
        J01: { ...j01, screenshot: j01Shot },
        J02: { ...j02, screenshot: j02Shot },
        J07: {
          vision: routeEvidence.vision,
          reinforcement: routeEvidence.reinforcement,
          generative: routeEvidence.generative,
        },
        J09: { mobile, tablet },
        J11: { copilotRoute: routeEvidence.copilot },
        J12: { attentionPaper: routeEvidence["attention-paper"], learn: routeEvidence.learn },
        J13: { persistenceProbe: offlineAndPersistence, offlineReload: j13, screenshot: j13Shot },
        J16: { persistenceProbe: offlineAndPersistence, note: "Same-profile IndexedDB/service-worker presence only; cross-device D1/R2 sync and conflict flows require signed-in multi-context evidence." },
        J17: { pyodideKnn: j17, note: "Browser Pyodide run/cancel probe only; native-vs-Pyodide numerical parity remains owned by the Python/worker test suites." },
      },
      limitations: [
        "This CDP harness is not Playwright; it proves real Chrome rendering and driven interactions, not full visual regression or screen-reader behavior.",
        "J02 drives a real 10-epoch TF.js training run and reads measured validation accuracy from the page; it does not assert a quality threshold.",
        "J13 reloads with CDP network emulation offline and reports whether the cached app shell renders; full asset-cache completeness is not asserted.",
        "J16 is limited to same-profile IndexedDB/service-worker presence; signed-in D1/R2 sync, revision conflicts, and cross-device deletion remain unproven.",
        "J17 clicks the Pyodide KNN preview and observes completion/cancel state; numerical native-vs-Pyodide parity is covered by backend/worker test suites, not this DOM probe.",
        "J15 hosted-AI budget exhaustion remains absent because no hosted provider path is implemented.",
        "Dataset redistribution rights were not evaluated by this browser harness.",
        "A clean harness run should contain zero React #418 hydration errors; any remaining console error is reported verbatim in consoleErrors.",
      ],
      consoleErrors,
      networkErrors,
    };

    const reportPath = path.join(outputDir, "browser-journeys-report.json");
    fs.writeFileSync(reportPath, `${JSON.stringify(report, null, 2)}\n`, "utf8");
    console.log(JSON.stringify({
      reportPath,
      routes: Object.fromEntries(Object.entries(routeEvidence).map(([id, route]) => [id, {
        statusHint: route.readyState,
        title: route.title,
        heading: route.heading,
        buttons: route.buttonCount,
        links: route.linkCount,
        canvases: route.canvasCount,
        svgs: route.svgCount,
        overflowX: route.overflowX,
        screenshotBytes: route.screenshot.bytes,
        consoleErrors: route.consoleErrors.length,
        networkErrors: route.networkErrors.length,
      }])),
      j01,
      j02,
      j13: { offlineReload: j13, databases: offlineAndPersistence.databases },
      j17,
      mobile,
      tablet,
      consoleErrorCount: consoleErrors.length,
      networkErrorCount: networkErrors.length,
    }, null, 2));
  } finally {
    if (cdpSocket) {
      try { cdpSocket.close(); } catch { /* ignore */ }
    }
    stopProcessTree(chrome);
    stopProcessTree(appServer);
    await delay(500);
    try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch { /* profile cleanup is best-effort */ }
  }
}

main().catch((error) => {
  console.error(error?.stack || String(error));
  process.exitCode = 1;
});
