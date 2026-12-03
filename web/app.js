// Natya — real-time mudra recognition in the browser.
// Pipeline: MediaPipe Hands (JS, on-device) -> normalize landmarks ->
// ONNX classifier (asamyukta if one hand, samyukta if two) -> render.

// Keep this version equal to mediapipe in requirements.txt (the Python
// package that extracted the training landmarks); tests/test_versions.py
// checks it. Same-model-file isn't enough: tasks-vision 0.10.3 reported the
// opposite handedness label to Python 0.10.21 for the same image.
import { HandLandmarker, PoseLandmarker, FilesetResolver } from
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/+esm";
import * as ort from
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.17.0/+esm";
import { orderHandsByHandedness } from "./hand_order.js";

// Point onnxruntime-web at its WASM binaries on the CDN. The ESM build
// doesn't auto-locate them, so we set this explicitly. numThreads=1 avoids
// requiring COOP/COEP headers, which a static file server doesn't send.
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.17.0/dist/";
ort.env.wasm.numThreads = 1;

// Local dev talks to the local FastAPI server; anywhere else (the Vercel
// deploy) talks to the Render one — see DEPLOY.md.
const IS_LOCAL = ["localhost", "127.0.0.1"].includes(location.hostname);
const BACKEND_URL = IS_LOCAL ? "http://localhost:8001" : "https://natya-api.onrender.com";

const video = document.getElementById("video");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");
const predEl = document.getElementById("prediction");
const confEl = document.getElementById("confidence");
const statusEl = document.getElementById("status");
const interpretEl = document.getElementById("interpretation");

const HAND_LANDMARKS = 21;
const COORDS = 3;
const MIDDLE_MCP = 9;

let handLandmarker;
let poseLandmarker;
let asamyuktaSession;
let samyuktaSession;
let classes;
let mudraDisplayNames = {};

// Classifier labels use the Samarth0710 dataset's spellings; the KB and LLM
// use standard Sanskrit transliteration (web/models/mudra_display_names.json).
// Mapping at prediction time means everything downstream sees one name.
function canonicalName(rawLabel) {
  return mudraDisplayNames[rawLabel] || rawLabel;
}

// --- Landmark normalization (mirrors src/data/preprocess.py) ---

function normalizeSingleHand(landmarks) {
  const out = new Float32Array(HAND_LANDMARKS * COORDS);
  const wx = landmarks[0].x, wy = landmarks[0].y, wz = landmarks[0].z;
  const mx = landmarks[MIDDLE_MCP].x - wx;
  const my = landmarks[MIDDLE_MCP].y - wy;
  const mz = landmarks[MIDDLE_MCP].z - wz;
  let scale = Math.hypot(mx, my, mz);
  if (scale < 1e-6) scale = 1;
  for (let i = 0; i < HAND_LANDMARKS; i++) {
    out[i * 3 + 0] = (landmarks[i].x - wx) / scale;
    out[i * 3 + 1] = (landmarks[i].y - wy) / scale;
    out[i * 3 + 2] = (landmarks[i].z - wz) / scale;
  }
  return out;
}

function normalizeTwoHands(left, right) {
  // Shared coordinate space: centroid of wrists, average wrist-to-MCP scale.
  const out = new Float32Array(2 * HAND_LANDMARKS * COORDS);
  const cx = (left[0].x + right[0].x) / 2;
  const cy = (left[0].y + right[0].y) / 2;
  const cz = (left[0].z + right[0].z) / 2;
  const sL = Math.hypot(
    left[MIDDLE_MCP].x - left[0].x,
    left[MIDDLE_MCP].y - left[0].y,
    left[MIDDLE_MCP].z - left[0].z
  );
  const sR = Math.hypot(
    right[MIDDLE_MCP].x - right[0].x,
    right[MIDDLE_MCP].y - right[0].y,
    right[MIDDLE_MCP].z - right[0].z
  );
  let scale = (sL + sR) / 2;
  if (scale < 1e-6) scale = 1;
  for (let i = 0; i < HAND_LANDMARKS; i++) {
    out[i * 3 + 0] = (left[i].x - cx) / scale;
    out[i * 3 + 1] = (left[i].y - cy) / scale;
    out[i * 3 + 2] = (left[i].z - cz) / scale;
  }
  const off = HAND_LANDMARKS * COORDS;
  for (let i = 0; i < HAND_LANDMARKS; i++) {
    out[off + i * 3 + 0] = (right[i].x - cx) / scale;
    out[off + i * 3 + 1] = (right[i].y - cy) / scale;
    out[off + i * 3 + 2] = (right[i].z - cz) / scale;
  }
  return out;
}

function softmax(logits) {
  const max = Math.max(...logits);
  const exps = logits.map(v => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map(v => v / sum);
}

// --- Temporal smoothing ---
// Average softmax over the last ~333ms of frames. Reset when the hand mode
// changes (the two classifiers have different label spaces) or no hand is
// detected.
const SMOOTHING_WINDOW = 10;
let probBuffer = [];
let bufferMode = null;

function smoothProbs(probs, mode) {
  if (mode !== bufferMode) {
    probBuffer = [];
    bufferMode = mode;
  }
  probBuffer.push(probs);
  if (probBuffer.length > SMOOTHING_WINDOW) probBuffer.shift();
  const avg = new Array(probs.length).fill(0);
  for (const p of probBuffer) {
    for (let i = 0; i < p.length; i++) avg[i] += p[i];
  }
  for (let i = 0; i < avg.length; i++) avg[i] /= probBuffer.length;
  return avg;
}

function resetBuffer() {
  probBuffer = [];
  bufferMode = null;
}

// --- Landmark smoothing ---
// MediaPipe landmarks jitter even on a still hand, which shakes the overlay,
// adds classifier noise and flips pose context. An EMA per landmark slot
// smooths all three. Slots follow the handedness order set in loop(); a
// change in hand count resets the state.
const LANDMARK_SMOOTHING_ALPHA = 0.4; // weight on the new frame; lower = smoother, more lag
let smoothedHandsState = [];
let smoothedPoseState = null;

function smoothLandmarks(raw, prevState, alpha) {
  if (!raw) return null;
  if (!prevState || raw.length !== prevState.length) {
    return raw.map(lm => ({ x: lm.x, y: lm.y, z: lm.z }));
  }
  for (let i = 0; i < raw.length; i++) {
    prevState[i].x += alpha * (raw[i].x - prevState[i].x);
    prevState[i].y += alpha * (raw[i].y - prevState[i].y);
    prevState[i].z += alpha * (raw[i].z - prevState[i].z);
  }
  return prevState;
}

function smoothHands(rawHands) {
  if (rawHands.length !== smoothedHandsState.length) {
    smoothedHandsState = rawHands.map(h => h.map(lm => ({ x: lm.x, y: lm.y, z: lm.z })));
    return smoothedHandsState;
  }
  for (let i = 0; i < rawHands.length; i++) {
    smoothedHandsState[i] = smoothLandmarks(rawHands[i], smoothedHandsState[i], LANDMARK_SMOOTHING_ALPHA);
  }
  return smoothedHandsState;
}

function smoothPose(rawPoseList) {
  if (!rawPoseList || rawPoseList.length === 0) {
    smoothedPoseState = null;
    return null;
  }
  smoothedPoseState = smoothLandmarks(rawPoseList[0], smoothedPoseState, LANDMARK_SMOOTHING_ALPHA);
  return [smoothedPoseState];
}

// --- Display stabilization ---
// Near a decision boundary the argmax of the smoothed distribution can still
// flicker. A new label must win several consecutive frames before it's shown,
// which also keeps the interpretation-stability timer from resetting.
const DISPLAY_HYSTERESIS_FRAMES = 3; // ~100ms at 30fps — short enough to feel instant
let confirmedPred = null;
let candidateLabel = null;
let candidateCount = 0;

function stabilizeForDisplay(pred) {
  if (!pred) {
    confirmedPred = null;
    candidateLabel = null;
    candidateCount = 0;
    return null;
  }
  if (confirmedPred && pred.name === confirmedPred.name) {
    candidateLabel = null;
    candidateCount = 0;
    confirmedPred = pred; // confidence/type stay live every frame once confirmed
    return confirmedPred;
  }
  if (pred.name === candidateLabel) {
    candidateCount++;
  } else {
    candidateLabel = pred.name;
    candidateCount = 1;
  }
  if (candidateCount >= DISPLAY_HYSTERESIS_FRAMES) {
    confirmedPred = pred;
    candidateLabel = null;
    candidateCount = 0;
    return confirmedPred;
  }
  return confirmedPred; // not yet confirmed — keep showing the last confirmed label, if any
}

// --- Context stabilization ---
// A wrist near a threshold can flip context ("near chest" / "near face"),
// and since context is part of the interpretation key, each flip restarts
// the request. Majority-vote over a short window, and require a new
// majority to hold for CONTEXT_COMMIT_MS (pose z in particular is noisy).
const CONTEXT_SMOOTHING_WINDOW = 15; // ~0.5s at 30fps
const CONTEXT_COMMIT_MS = 1500;
let contextBuffer = [];
let committedContext = undefined; // undefined = nothing committed yet
let pendingContext = undefined;
let pendingSince = 0;

function smoothContext(rawContext) {
  contextBuffer.push(rawContext);
  if (contextBuffer.length > CONTEXT_SMOOTHING_WINDOW) contextBuffer.shift();
  const counts = new Map();
  for (const c of contextBuffer) counts.set(c, (counts.get(c) || 0) + 1);
  let best = null, bestCount = -1;
  for (const [c, n] of counts) {
    if (n > bestCount) { best = c; bestCount = n; }
  }
  // Gaining context from none (hand or pose just (re)appeared) commits at
  // once; only switching between two real contexts has to wait it out.
  if (committedContext === undefined || committedContext === null || best === committedContext) {
    committedContext = best;
    pendingContext = undefined;
    return committedContext;
  }
  const now = performance.now();
  if (best !== pendingContext) {
    pendingContext = best;
    pendingSince = now;
  } else if (now - pendingSince >= CONTEXT_COMMIT_MS) {
    committedContext = best;
    pendingContext = undefined;
  }
  return committedContext;
}

// --- Skeleton overlay ---

const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],
  [0,5],[5,6],[6,7],[7,8],
  [0,9],[9,10],[10,11],[11,12],
  [0,13],[13,14],[14,15],[15,16],
  [0,17],[17,18],[18,19],[19,20],
  [5,9],[9,13],[13,17],
];

function drawHand(landmarks) {
  const w = canvas.width, h = canvas.height;
  ctx.strokeStyle = "rgba(212, 165, 116, 0.85)";
  ctx.lineWidth = 2;
  for (const [a, b] of HAND_CONNECTIONS) {
    ctx.beginPath();
    ctx.moveTo(landmarks[a].x * w, landmarks[a].y * h);
    ctx.lineTo(landmarks[b].x * w, landmarks[b].y * h);
    ctx.stroke();
  }
  ctx.fillStyle = "rgba(245, 245, 245, 0.95)";
  for (const lm of landmarks) {
    ctx.beginPath();
    ctx.arc(lm.x * w, lm.y * h, 3, 0, 2 * Math.PI);
    ctx.fill();
  }
}

// --- Pose context extraction ---
// Cheap, threshold-based rules over MediaPipe Pose landmarks (normalized
// image coordinates, y=0 at top). These give the LLM body-position context
// beyond the raw mudra name — "Pataka near the chest" and "Pataka raised
// above the head" retrieve different viniyogas. Thresholds are hand-tuned
// against a webcam framing where the torso fills most of the vertical
// frame; they're heuristics, not biomechanical constants.
const POSE = {
  NOSE: 0, L_SHOULDER: 11, R_SHOULDER: 12,
  L_WRIST: 15, R_WRIST: 16, L_HIP: 23, R_HIP: 24,
};
const RAISED_MARGIN = 0.05;
const FACE_BAND = 0.08;
const CHEST_TOP_MARGIN = 0.03;
const FORWARD_Z_MARGIN = 0.15;
// Pose landmarks are extrapolated for body parts outside the frame, so only
// trust ones that are on screen and, when MediaPipe reports it, visible.
const MIN_POSE_VISIBILITY = 0.5;
// The pose wrist must line up with the detected hand's wrist.
const MAX_HAND_TO_POSE_WRIST = 0.15;

function onScreen(lm) {
  if (lm.x < 0 || lm.x > 1 || lm.y < 0 || lm.y > 1) return false;
  return !(lm.visibility > 0 && lm.visibility < MIN_POSE_VISIBILITY);
}

function wristContext(poseLm, wristIdx, shoulderIdx, hipIdx) {
  const wrist = poseLm[wristIdx];
  const shoulder = poseLm[shoulderIdx];
  const hip = poseLm[hipIdx];
  const nose = poseLm[POSE.NOSE];
  const feats = [];
  if (!onScreen(wrist) || !onScreen(shoulder) || !onScreen(nose)) return feats;

  if (wrist.y < nose.y - RAISED_MARGIN) {
    feats.push("arm raised above head");
  } else if (Math.abs(wrist.y - nose.y) < FACE_BAND) {
    feats.push("hand near face");
  } else if (wrist.y > shoulder.y - CHEST_TOP_MARGIN && wrist.y < hip.y) {
    feats.push("hand near chest");
  }
  if (shoulder.z - wrist.z > FORWARD_Z_MARGIN) {
    feats.push("arm extended forward");
  }
  return feats;
}

// Associates each detected hand with the nearer pose wrist (left/right) by
// on-screen distance, then derives context features for it. If pose isn't
// detected (person out of frame, poor lighting), returns null and the
// interpretation request simply omits context rather than failing.
function computePoseContext(poseLandmarksList, hands) {
  if (!poseLandmarksList || poseLandmarksList.length === 0 || hands.length === 0) {
    return null;
  }
  const poseLm = poseLandmarksList[0];
  const feats = new Set();
  for (const hand of hands) {
    const hx = hand[0].x, hy = hand[0].y;
    const dL = Math.hypot(poseLm[POSE.L_WRIST].x - hx, poseLm[POSE.L_WRIST].y - hy);
    const dR = Math.hypot(poseLm[POSE.R_WRIST].x - hx, poseLm[POSE.R_WRIST].y - hy);
    const useLeft = dL <= dR;
    if (Math.min(dL, dR) > MAX_HAND_TO_POSE_WRIST) continue;
    for (const f of wristContext(
      poseLm,
      useLeft ? POSE.L_WRIST : POSE.R_WRIST,
      useLeft ? POSE.L_SHOULDER : POSE.R_SHOULDER,
      useLeft ? POSE.L_HIP : POSE.R_HIP,
    )) feats.add(f);
  }
  return feats.size ? Array.from(feats).join(", ") : null;
}

// --- LLM interpretation ---
// Only fires once a prediction has been stable for STABLE_MS at reasonable
// confidence — mudra transitions are noisy frame-to-frame, and we don't want
// to spam the LLM (or the UI) on every intermediate hand shape.
const STABLE_MS = 1000;
const CONFIDENCE_THRESHOLD = 0.6;

// The Render backend sleeps after 15 idle minutes and can take most of a
// minute to cold-start (DEPLOY.md). Say so if the first token is slow, and
// give up with a retry hint rather than showing loading dots indefinitely.
const WAKING_NOTICE_MS = 3000;
const FIRST_TOKEN_TIMEOUT_MS = 90000;

let stableLabel = null;
let stableSince = 0;
let lastInterpretedKey = null;
let currentAbortController = null;
let activeMudra = null; // mudra the panel currently reflects (loading or streamed text)

// The interpretation panel is plain text, not markdown-rendered, so strip
// the model's emphasis and list markers rather than showing them literally.
function stripMarkdown(text) {
  return text
    .replace(/\*\*(.*?)\*\*/g, "$1")
    .replace(/\*\*/g, "")
    .replace(/^[ \t]*(?:[•*-]|\d+[.)])[ \t]+/gm, "");
}

function setInterpretationPlaceholder() {
  interpretEl.innerHTML = '<span class="placeholder">Hold a mudra steady to see its interpretation</span>';
}

function showInterpretationLoading() {
  interpretEl.innerHTML =
    '<span class="loading-dots"><span></span><span></span><span></span></span>';
}

function resetInterpretation() {
  if (currentAbortController) currentAbortController.abort();
  stableLabel = null;
  lastInterpretedKey = null;
  activeMudra = null;
  setInterpretationPlaceholder();
}

// Clears/aborts whatever's currently shown without touching stability
// tracking — used when the top-1 mudra changes but hasn't been stable long
// enough yet to start a new interpretation. Keeps stale text from a
// previous mudra on screen while a new one is still being recognized.
function clearActiveInterpretation() {
  if (currentAbortController) currentAbortController.abort();
  activeMudra = null;
  lastInterpretedKey = null;
  setInterpretationPlaceholder();
}

async function maybeInterpret(mudras, context) {
  const key = `${mudras.join(",")}|${context || ""}`;
  if (key === lastInterpretedKey) return;
  console.info(`[interpret] ${lastInterpretedKey ?? "(none)"} -> ${key}`);
  lastInterpretedKey = key;
  activeMudra = mudras[0];

  if (currentAbortController) currentAbortController.abort();
  const controller = new AbortController();
  currentAbortController = controller;

  showInterpretationLoading();
  let first = true;
  let raw = "";
  let timedOut = false;
  // Both timers check the signal: a mudra change aborts the controller, and
  // a timer could fire before the aborted fetch's catch/finally clears it.
  const wakingTimer = setTimeout(() => {
    if (controller.signal.aborted) return;
    interpretEl.innerHTML =
      '<span class="placeholder">Waking the server. The first request can take up to a minute.</span>';
  }, WAKING_NOTICE_MS);
  const timeoutTimer = setTimeout(() => {
    if (controller.signal.aborted) return;
    timedOut = true;
    controller.abort();
  }, FIRST_TOKEN_TIMEOUT_MS);
  const clearTimers = () => {
    clearTimeout(wakingTimer);
    clearTimeout(timeoutTimer);
  };
  try {
    const res = await fetch(`${BACKEND_URL}/interpret/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mudras, context: context || null }),
      signal: controller.signal,
    });
    if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);

    // sse-starlette writes "event: <type>\r\ndata: <payload>\r\n\r\n" blocks.
    // Per the SSE spec only one space after "data:" is a delimiter; tokens
    // often start with a meaningful space (" the"), so keep the rest.
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
      const blocks = buf.split("\n\n");
      buf = blocks.pop();
      for (const block of blocks) {
        let eventType = "message";
        let data = "";
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) eventType = line.slice(6).trim();
          else if (line.startsWith("data:")) {
            let val = line.slice(5);
            if (val.startsWith(" ")) val = val.slice(1);
            data += val;
          }
        }
        if (eventType === "token" && data) {
          if (first) {
            clearTimers();
            interpretEl.textContent = "";
            first = false;
          }
          // Strip markdown from the full buffer, not per chunk: a "**"
          // marker can be split across chunks.
          raw += data;
          interpretEl.textContent = stripMarkdown(raw);
        }
      }
    }
  } catch (err) {
    if (timedOut) {
      // lastInterpretedKey stays set, so holding the same mudra doesn't
      // re-request in a loop; lowering the hand or changing mudra clears
      // it, and the next stable hold retries.
      console.warn(`Interpretation timed out after ${FIRST_TOKEN_TIMEOUT_MS / 1000}s with no response`);
      interpretEl.textContent = "The server is taking longer than usual. Hold the mudra again to retry.";
    } else if (err.name !== "AbortError") {
      console.error("Interpretation request failed:", err);
      interpretEl.textContent = "Interpretation unavailable — is the server running?";
    }
  } finally {
    clearTimers();
  }
}

function updateInterpretationState(pred, context) {
  if (!pred) {
    if (stableLabel !== null || activeMudra !== null) resetInterpretation();
    return;
  }
  if (pred.name !== stableLabel) {
    stableLabel = pred.name;
    stableSince = performance.now();
  }
  // Clear an interpretation for a mudra we're no longer predicting.
  if (activeMudra !== null && activeMudra !== pred.name) {
    clearActiveInterpretation();
  }
  const stableFor = performance.now() - stableSince;
  if (stableFor >= STABLE_MS && pred.conf > CONFIDENCE_THRESHOLD) {
    maybeInterpret([pred.name], context);
  }
}

// --- Inference loop ---

async function predict(handsList) {
  if (handsList.length === 0) {
    resetBuffer();
    return null;
  }
  if (handsList.length === 1) {
    const x = normalizeSingleHand(handsList[0]);
    const t = new ort.Tensor("float32", x, [1, HAND_LANDMARKS * COORDS]);
    const r = await asamyuktaSession.run({ landmarks: t });
    const logits = Array.from(r.logits.data);
    const probs = smoothProbs(softmax(logits), "asamyukta");
    const idx = probs.indexOf(Math.max(...probs));
    return { name: canonicalName(classes.asamyukta[idx]), conf: probs[idx], type: "asamyukta" };
  }
  const x = normalizeTwoHands(handsList[0], handsList[1]);
  const t = new ort.Tensor("float32", x, [1, 2 * HAND_LANDMARKS * COORDS]);
  const r = await samyuktaSession.run({ landmarks: t });
  const logits = Array.from(r.logits.data);
  const probs = smoothProbs(softmax(logits), "samyukta");
  const idx = probs.indexOf(Math.max(...probs));
  return { name: canonicalName(classes.samyukta[idx]), conf: probs[idx], type: "samyukta" };
}

let lastVideoTime = -1;

async function loop() {
  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    // IMAGE mode, as in training (src/features/extractor.py): every frame runs
    // palm detection. VIDEO mode tracks the first hand and suppressed a second
    // palm that overlapped it, missing one hand in two-hand mudras like Anjali.
    const results = handLandmarker.detect(video);

    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Order by handedness before smoothing, so both the classifier input and
    // the per-slot EMA see the same hand in the same slot every frame.
    const hands = smoothHands(orderHandsByHandedness(
      results.landmarks || [], results.handedness));
    for (const h of hands) drawHand(h);

    const rawPred = await predict(hands);
    const pred = stabilizeForDisplay(rawPred);
    if (pred) {
      predEl.textContent = pred.name;
      confEl.textContent = `${pred.type} • ${Math.round(pred.conf * 100)}% confidence`;
    } else {
      predEl.textContent = "—";
      confEl.textContent = "Show one or two hands";
    }

    // Pose is best-effort: without it, interpretation runs with no context.
    let context = null;
    if (poseLandmarker) {
      try {
        const poseResults = poseLandmarker.detectForVideo(video, performance.now());
        context = computePoseContext(smoothPose(poseResults.landmarks), hands);
      } catch (err) {
        console.warn("Pose detection failed, continuing without context:", err);
      }
    }
    context = smoothContext(context);
    updateInterpretationState(pred, context);
  }
  requestAnimationFrame(loop);
}

async function main() {
  statusEl.textContent = "Loading MediaPipe…";
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm"
  );
  handLandmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    },
    runningMode: "IMAGE",
    numHands: 2,
    minHandDetectionConfidence: 0.5,
  });

  // Pose only supplies coarse context for the LLM, so the lite model is
  // enough. If it fails to load, carry on without context.
  try {
    poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
      },
      runningMode: "VIDEO",
      numPoses: 1,
    });
  } catch (err) {
    console.warn("PoseLandmarker failed to load, continuing without pose context:", err);
    poseLandmarker = null;
  }

  statusEl.textContent = "Loading classifiers…";
  asamyuktaSession = await ort.InferenceSession.create("./models/asamyukta_int8.onnx");
  samyuktaSession = await ort.InferenceSession.create("./models/samyukta_int8.onnx");
  classes = await fetch("./models/classes.json").then(r => r.json());
  mudraDisplayNames = await fetch("./models/mudra_display_names.json").then(r => r.json());

  statusEl.textContent = "Requesting camera…";
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: 640, height: 480, facingMode: "user" },
  });
  video.srcObject = stream;
  await new Promise(r => (video.onloadedmetadata = r));

  statusEl.textContent = "Live — show a mudra";
  loop();
}

// Start waking the backend now, while MediaPipe and the models load, so a
// cold start overlaps with page setup instead of the first interpretation.
// Fire-and-forget: the interpretation request handles a still-sleeping server.
fetch(`${BACKEND_URL}/health`).catch(() => {});

main().catch(err => {
  console.error(err);
  statusEl.textContent = `Error: ${err.message}`;
});
