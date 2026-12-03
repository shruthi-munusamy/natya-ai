# Natya AI

| One-hand mudras | Two-hand mudras |
|---|---|
| ![One-hand mudra demo](docs/demo-one-hand.gif) | ![Two-hand mudra demo](docs/demo-two-hand.gif) |

Real-time Bharatanatyam mudra recognition in the browser, with an LLM that explains each mudra's traditional meaning (viniyoga) using only entries from an expert-verified knowledge base.

**Live demo:** [natya-ai-fawn.vercel.app](https://natya-ai-fawn.vercel.app). The API runs on Render's free tier, so the first explanation after a period of inactivity can take 30–60 seconds while the server starts.

## Why this project

In Bharatanatyam, a mudra (hand gesture) is a symbol as well as a shape. Each mudra has viniyogas, which are traditional meanings documented in texts such as the *Abhinaya Darpana*. The same mudra can carry different meanings depending on where it is held. Pataka raised above the head can represent a cloud, while Pataka held at the chest carries a different meaning.

Identifying the mudra is a classification problem. Explaining its meaning in context, without introducing meanings that are not canonical, is the more difficult problem, and it is the point at which a generic gesture classifier is no longer sufficient for a dancer or student. Natya AI addresses both. It classifies mudras in real time on the user's device and then streams an explanation grounded in a knowledge base that I verified against 14+ years of Bharatanatyam training.

## Results

| | Result |
|---|---|
| One-hand (asamyukta) mudras, 28 classes | 94.89% ± 0.53 top-1 on 1,656 test images (validation: 95.10% ± 0.30) |
| Two-hand (samyukta) mudras, 16 classes | 99.59% ± 0.14 top-1 on 489 test images (validation: 99.75% ± 0.09) |
| Accuracy on randomly rotated hands (in-plane) | 21% → 95% after rotation augmentation |
| LLM answers grounded in a canonical viniyoga | 100% with RAG vs. 45% without |
| LLM answers with a non-canonical meaning | 0% with RAG vs. 85% without |
| Classifier inference | 0.15 ms (one-hand), 0.32 ms (two-hand) median |

The data is split 70/15/15 into train, validation and test, stratified by class with seed 42. Validation only picks the best training epoch; the test split is used for nothing but these numbers. Accuracies are the mean ± standard deviation over 5 training seeds (42, 1, 2, 3, 4) on that fixed split (`scripts/eval_seeds.py`). The shipped models are the seed-42 runs, which score 95.59% (one-hand) and 99.59% (two-hand) on test; the one-hand figure is the best of the five seeds. All three splits come from the same studio-style dataset, so they do not measure live webcam accuracy. See [Limitations](#limitations).

## How it works

```
Webcam
  │
  ▼
MediaPipe Hands + Pose (JS, on-device, WASM)
  │  21 keypoints per hand, 33 pose landmarks
  ▼
Landmark normalization (wrist-centered, scale-normalized)
  │
  ▼
ONNX classifier (in-browser, onnxruntime-web)
  │  1 hand  -> asamyukta model (28 classes, attention)
  │  2 hands -> samyukta model  (16 classes, attention)
  ▼
Temporal smoothing (10-frame softmax average)
  │
  ▼
Stability gate (same top-1 label, >1s, >60% confidence)
  │
  ▼                                    Pose-derived context
  │                                    (arm raised / near chest /
  │                                    near face / extended forward)
  ▼                                              │
POST /interpret/stream  ◄───────────────────────┘
  │  (FastAPI + SSE)
  ▼
ChromaDB retrieval (top-6 viniyogas by embedding similarity,
  filtered to the detected mudra)
  │
  ▼
LLM (openai/gpt-oss-120b via Groq), restricted to the retrieved viniyogas
  │
  ▼
Streamed explanation → browser
```

Every stage before the `POST` runs on the user's device, so classification requires no server round trip.

## Issues and fixes

### Train/serve skew in landmark extraction

Live webcam testing repeatedly confused mudras that are visually distinct, such as Tripataka and Mayura, while validation accuracy remained above 97%. The cause was a mismatch between training and serving. The dataset landmarks had been extracted with MediaPipe's legacy Python API, whereas the browser uses the newer Tasks API, which runs a different landmark model.

To confirm the cause, I ran the same classifier on 222 dataset images using landmarks from each API. Legacy landmarks, which match the training data, scored 100%. Tasks landmarks, which match what the browser sends, scored 88.3%. Every error was an image that the legacy landmarks classified correctly and the Tasks landmarks did not.

That original script wasn't saved, so I later rebuilt the test (`eval/diagnostics/skew_test.py`) on the test split. A model trained on legacy landmarks scored 97.2% on legacy landmarks and 87.7% on Tasks landmarks for the same 1,631 images (97.5% vs. 85.7% on the 887 images of the classes that failed live). The errors are mostly but not entirely one-directional: 167 images were right with legacy landmarks and wrong with Tasks landmarks, and 12 the other way.

The extraction script now uses the Tasks API with the same model files that the browser loads. Landmarks were re-extracted for all 28,431 images, and both classifiers were retrained.

The first evaluation of the retrained model also scored 100%, which was inconsistent with the overall validation accuracy. On inspection, 81% of those 222 images were in the training set, so the test largely measured memorization. Repeating the evaluation on 909 held-out images from the same affected classes gave 96.4%, with residual confusion involving Katakamukha_1 and Tripataka. The currently shipped model, which also has the rotation fix below, scores 96.1% on the 901 test images of those classes.

One-hand validation accuracy (on the 80/20 split used at the time) decreased after this fix (97.70% → 96.20%). This decrease is expected. The earlier figure was measured on the same type of landmarks used in training, which is the condition that concealed the defect. The new figure reflects the landmarks that the browser sends.

### Orientation used as a shortcut feature

After that fix, two mudras were still misclassified live. Chandrakala was classified as Suchi, and Bramaram as Katakamukha_1, despite 97–99% validation recall. The dataset photographs hands almost entirely side-on, at a fixed tilt for each class. In 80% of Chandrakala samples, the axis from the wrist to the middle knuckle lies 48–79° from vertical. The normalization step removed position and scale but not rotation, so the classifier learned tilt as a feature.

Rotating validation hands to an upright orientation reproduced the problem offline, with 0% accuracy on upright Chandrakala and 21% overall under random in-plane rotation (18% with ±35° tilt added; `eval/diagnostics/rotation_test.json`). Adding random in-plane rotation during training (`random_rotate` in `src/data/preprocess.py`) fixed it, at a cost of about 1.7 points of validation accuracy at the time (96.20% → 94.52%, old 80/20 split). In the rebuilt test on the test split (`eval/diagnostics/rotation_test.py`, retraining the pre-fix model with the same settings), upright Chandrakala goes from 0% to 98% and accuracy under random in-plane rotation from 21% to 95%. The shipped model was trained without tilt, so with ±35° tilt added to the test it scores 72%.

An additional ±35° out-of-plane tilt was tested to simulate palm-facing views. It caused live Pataka to be classified as Sarpasirsha. The two mudras differ mainly by a slight cup and a backward angle of the hand, and the tilt augmentation produced that cue artificially. I first measured held-out Pataka→Sarpasirsha errors at 5% with tilt and 1% without, but that did not hold up across training seeds. Over three seeds each, the tilt models misread 3, 2 and 2 of 61 test-split Pataka images, and the roll-only models 1, 3 and 2 (`eval/diagnostics/rotation_test.py`, `eval/diagnostics/pataka_seeds.py`). The held-out data therefore shows no difference. Tilt was removed because of what happened live, which the studio-style validation images do not capture. Pataka is still occasionally classified as Sarpasirsha live, so this issue is not fully resolved.

### Prediction instability interrupting explanations

Per-frame predictions fluctuate as a hand moves between shapes. Averaging the softmax output over 10 frames stabilized the decision but not the displayed label. The pose context sent to the LLM ("near chest" vs. "near face") also fluctuated while the hand was stationary. Each change altered the request, so the app repeatedly canceled and restarted the LLM call before any text appeared. The fix combines an EMA filter on raw landmark positions with hysteresis on both the displayed label and the context string. The landmark filter, the softmax average, and the label hysteresis all reset when the hand leaves the frame.

### Two-hand input order and a MediaPipe version mismatch

The two-hand model is trained with the hand MediaPipe labels "Left" in the first slot, but the browser passed hands in detection order, which disagreed with label order in 49% of two-hand test images. Sorting by label in the browser at first made one image worse, not better. The browser's MediaPipe JS (0.10.3) labelled hands the opposite way from the Python package used for training (0.10.21) on the same image, even though both loaded the same model file. The browser now pins tasks-vision 0.10.21 to match training, sorts the two hands by label (`web/hand_order.js`), and a test fails if the two versions drift apart.

The bug had little measurable effect, because training already flips and swaps the hands as augmentation. Offline, label ordering raises the INT8 two-hand model's test accuracy from 97.14% to 99.39% (11 of 489 predictions change). In headless Chrome with a fake camera, with the ordering fix and the version pin in place (and hand detection still in VIDEO mode), 38 of 48 two-hand and 74 of 84 one-hand test-split images were classified correctly (`eval/diagnostics/browser/results.json`). The browser comparison with and without the ordering fix was run on images from the earlier validation split and its results weren't saved, so it isn't reported here. See `eval/diagnostics/two_hand_order.py`.

### Browser hand detection running in a different mode from training

In headless Chrome the app found both hands in only 37 of 48 two-hand images where the training pipeline found both. The two setups used the same model file, MediaPipe version, hand count (2) and confidence thresholds (0.5), but different running modes. Training runs MediaPipe in IMAGE mode, which detects palms in every frame. The browser ran it in VIDEO mode, which tracks the first hand and suppressed a second palm that overlapped it, as in Anjali. On the 11 images the browser missed, Python found both hands in all 11 in IMAGE mode but only 6 in VIDEO mode. The browser now runs hand detection in IMAGE mode, and a test checks that the browser's detector settings match the extractor's.

On 3 test-split images per class (`eval/diagnostics/browser/`), both hands are now detected in 45 of 48 two-hand images (was 39) and 45 are classified correctly (was 38). One-hand images are also detected more reliably: 80 of 84 are correct (was 74). The cost is a palm detection on every frame, which made hand detection about 20–35% slower in headless Chrome; that environment renders in software, so absolute timings there say little about a real browser. The fake camera letterboxes 666×500 photos into 640×480, which by itself loses some detections, so these counts are a lower bound.

### Model deprecation by the LLM provider

The interpreter was originally built against Groq's `llama-3.3-70b-versatile`, which Groq removed from its free tier during the project. Because the model name is defined in a single constant in `src/llm/interpreter.py`, switching to `openai/gpt-oss-120b` required a one-line change.

## Design decisions

**Two classifiers, split by hand count.** One-hand and two-hand mudras are geometrically different problems. Attention over the 21 keypoints helps the one-hand model separate shapes that differ only in relative finger geometry, such as the Katakamukha variants. On two-hand mudras, the attention model and an MLP baseline originally performed equally. After retraining on the corrected landmarks, the attention model leads on the test split across 5 seeds (99.59% ± 0.14 vs. 97.75% ± 0.14 for the MLP; one-hand: 94.89% ± 0.53 vs. 87.54% ± 0.30). This result suggests that landmark noise, and not only the small sample size, caused the original tie.

**RAG instead of fine-tuning.** Viniyoga interpretation is selection from a curated set of meanings that grows over time, not a fixed label space. Retrieval makes every answer traceable to a specific knowledge base entry, and adding or correcting a meaning requires no retraining.

**In-browser ONNX inference.** Classifying on the user's device avoids per-request cost and network delay, and no webcam video is sent to a server. INT8 dynamic quantization shrinks both models (one-hand: 456 KB → 193 KB; two-hand: 1,404 KB → 473 KB) with negligible accuracy loss.

**An authored knowledge base.** Generic web sources are often inaccurate about viniyogas, and the no-RAG results show the LLM producing non-canonical meanings when it relies on its own knowledge. The entries were drafted with AI assistance from the *Abhinaya Darpana* and then verified against my 14+ years of Bharatanatyam training.

## Detailed results

### Classifier accuracy

The tables use the classifier's raw labels, which follow the dataset's spellings ("Pathaka", "Tripathaka"). The app maps these to standard Sanskrit transliteration ("Pataka", "Tripataka") for display and knowledge base lookups through [`web/models/mudra_display_names.json`](web/models/mudra_display_names.json).

<details>
<summary>Per-class F1 (asamyukta), test split</summary>

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Aralam | 0.961 | 0.961 | 0.961 | 76 |
| Mayura | 0.935 | 0.986 | 0.960 | 73 |
| Sikharam | 0.986 | 1.000 | 0.993 | 69 |
| Ardhachandran | 0.986 | 1.000 | 0.993 | 68 |
| Trishulam | 0.984 | 0.926 | 0.955 | 68 |
| Kapith | 0.901 | 0.955 | 0.928 | 67 |
| Chandrakala | 1.000 | 0.984 | 0.992 | 63 |
| Tripathaka | 0.937 | 0.937 | 0.937 | 63 |
| Hamsasyam | 0.952 | 0.952 | 0.952 | 62 |
| Katrimukha | 0.984 | 0.968 | 0.976 | 62 |
| Ardhapathaka | 0.967 | 0.967 | 0.967 | 61 |
| Mushti | 1.000 | 0.967 | 0.983 | 61 |
| Pathaka | 0.922 | 0.967 | 0.944 | 61 |
| Shukatundam | 0.918 | 0.918 | 0.918 | 61 |
| Suchi | 0.952 | 0.983 | 0.967 | 60 |
| Chaturam | 0.983 | 1.000 | 0.992 | 59 |
| Padmakosha | 0.982 | 0.966 | 0.974 | 58 |
| Katakamukha_3 | 0.963 | 0.912 | 0.937 | 57 |
| Tamarachudam | 0.929 | 0.912 | 0.920 | 57 |
| Bramaram | 0.929 | 0.929 | 0.929 | 56 |
| Katakamukha_1 | 0.926 | 0.893 | 0.909 | 56 |
| Sarpasirsha | 0.980 | 0.926 | 0.952 | 54 |
| Simhamukham | 0.960 | 0.889 | 0.923 | 54 |
| Katakamukha_2 | 0.944 | 1.000 | 0.971 | 51 |
| Kangulam | 0.938 | 0.938 | 0.938 | 48 |
| Mukulam | 0.957 | 0.978 | 0.968 | 46 |
| Mrigasirsha | 0.956 | 1.000 | 0.977 | 43 |
| Alapadmam | 0.929 | 0.929 | 0.929 | 42 |

</details>

<details>
<summary>Per-class F1 (samyukta), test split</summary>

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Kapotham | 1.000 | 1.000 | 1.000 | 72 |
| Shanka | 1.000 | 1.000 | 1.000 | 55 |
| Anjali | 1.000 | 1.000 | 1.000 | 47 |
| Kartariswastika | 1.000 | 1.000 | 1.000 | 44 |
| Garuda | 1.000 | 1.000 | 1.000 | 33 |
| Pasha | 1.000 | 1.000 | 1.000 | 33 |
| Karkatta | 1.000 | 1.000 | 1.000 | 29 |
| Katakavardhana | 1.000 | 1.000 | 1.000 | 28 |
| Kilaka | 1.000 | 1.000 | 1.000 | 27 |
| Swastikam | 0.931 | 1.000 | 0.964 | 27 |
| Sakata | 1.000 | 1.000 | 1.000 | 25 |
| Khatva | 1.000 | 1.000 | 1.000 | 22 |
| Berunda | 1.000 | 1.000 | 1.000 | 16 |
| Nagabandha | 1.000 | 0.875 | 0.933 | 16 |
| Pushpaputa | 1.000 | 1.000 | 1.000 | 10 |
| Samputa | 1.000 | 1.000 | 1.000 | 5 |

</details>

| Asamyukta confusion matrix | Samyukta confusion matrix |
|---|---|
| ![asamyukta confusion matrix](eval/confusion_matrix_asamyukta.png) | ![samyukta confusion matrix](eval/confusion_matrix_samyukta.png) |

The tables and confusion matrices are for the shipped (seed-42) models on the test split. Full numbers, including validation, are in [`eval/classifier_metrics.json`](eval/classifier_metrics.json). Regenerate them with `python scripts/eval_all_classifiers.py`; the per-seed results are in [`eval/seed_results.json`](eval/seed_results.json) (`python scripts/eval_seeds.py`).

### LLM faithfulness: RAG vs. no RAG

I ran 20 (mudra, context) test cases through the same model, with the current prompt, with and without retrieval, and scored each answer against the canonical knowledge base.

| Metric | With RAG | Without RAG |
|---|---|---|
| Grounded in a canonical viniyoga | **100%** | 45% |
| Claimed a non-canonical viniyoga | **0%** | 85% |
| Top meaning matches the given context | **100%** | 40% |
| Attributed meanings that are non-canonical | **0 of 70** | 70 of 119 |

The grounded and context checks are lexical-overlap heuristics. The non-canonical check splits each answer into sentences and has a judge model from a different family (`qwen/qwen3.8-27b`) list every meaning each sentence attributes to the mudra and match it to the knowledge base or to none. An earlier version of the eval only checked phrases the model had put in **bold**. It stopped working once the prompt asked for plain prose, and it under-counted: under it, no-RAG answers showed 10% non-canonical claims, against 85% with sentence-level checking. The judge is strict but not uniformly so. For Mayura it counts "pride" and "regal poise" as non-canonical, since the knowledge base lists only the peacock itself and unrelated uses, yet it accepts "the splendor of a divine or heroic figure" as "a famous or renowned person". Re-running the judge three times on the same 40 saved answers (`eval/judge_consistency.py`) gave the same RAG result every time (0 of 70 meanings non-canonical) and no-RAG non-canonical rates of 85%, 85% and 90% (86.7% ± 2.9). The no-RAG difference comes from one answer that flipped in one run; the claim-level rate stayed at 58.5–58.8%. The full transcripts and every per-sentence judgment are in [`eval/llm_faithfulness.json`](eval/llm_faithfulness.json) for manual review. Regenerate with `python scripts/eval_llm.py` (requires `GROQ_API_KEY`).

### Latency

| Stage | P50 | P95 | Mean |
|---|---|---|---|
| Asamyukta classifier inference¹ | 0.15 ms | 2.35 ms | 0.57 ms |
| Samyukta classifier inference¹ | 0.32 ms | 2.81 ms | 0.70 ms |
| LLM time to first token (HTTP, Groq) | 413 ms | 1171 ms | 547 ms |
| End to end² (classify → first token) | ~413 ms | ~1173 ms | ~548 ms |

Measured on an Apple M1 (8 cores, 16 GB RAM, macOS 14.5) with Python 3.11 and onnxruntime 1.26.0: 200 classifier runs per model after 10 warm-up runs, and 10 LLM requests to a local server calling Groq over a home connection. The classifier P95 and mean are sensitive to other load on the machine; the medians are the stable figures. Both classifiers are the shipped INT8 attention models.

¹ Measured with onnxruntime's native CPU backend as a proxy for the browser's WASM backend, which is slower. At the median, the LLM call takes more than 1,000 times as long as either classifier.
² Excludes the 1-second stability delay (`STABLE_MS` in `web/app.js`), which is a deliberate UX choice that prevents the app from reacting to transitional hand shapes. Regenerate with `python scripts/eval_latency.py` while the server is running.

## Limitations

- **Static poses only.** The classifier processes one hand shape per frame. It cannot recognize two different mudras held on two hands at once, because the two-hand model covers only 16 specific combined shapes. It also cannot recognize gestures traced through space or mudras defined by motion, such as Sandamsha. Supporting these cases would require a sequence model and training data that does not yet exist.
- **Partial bends are not recognized until fully formed.** The dataset contains only completed poses, so mudras that differ by degree of finger bend (Pataka → Tripataka, Pataka ↔ Ardhapataka) change labels only when the hand matches the dataset's version of the target. The dataset's Tripataka uses a full ring-finger bend rather than the canonical half bend, so the model learned the dataset's convention.
- **Closed set.** A mudra outside the 28 + 16 trained classes, such as Hamsapaksha, is always reported as its nearest known class, because the model has no "none of the above" option.
- **Two-hand detection.** MediaPipe detects both hands in only about 24% of the dataset's two-hand images, because samyukta mudras bring the hands close together and the hands occlude each other. The two-hand model is trained and evaluated on the roughly 3,254 samples that pass this filter. In the browser, a fake-camera test on held-out images detects both hands in 45 of 48 two-hand images.
- **Live accuracy differs from validation.** Validation images come from the same studio-style collection as the training images. Live testing to date has involved one person on one camera setup. Webcam lighting, background, and hand presentation still cause errors that the fixes above do not address. Several confusions observed in early live testing predate the landmark fix and have not been retested.

## Setup and reproduction

```bash
# 1. Environment (Python 3.11 required; mediapipe has no 3.13 wheel)
conda create -n natya python=3.11 -y
conda activate natya
pip install -r requirements.txt

# 2. Secrets
cp .env.example .env
# edit .env and set GROQ_API_KEY (https://console.groq.com/keys)

# 3. Dataset + landmark extraction (downloads Samarth0710/bharatanatyam-mudra-dataset,
#    about 28k images; caches extracted landmarks to data/landmarks.npz)
python scripts/extract_landmarks.py

# 4. Train both classifiers (checkpoints saved to checkpoints/)
#    These exact commands reproduce the shipped models (seed 42; 80 and 60 epochs
#    by default). Training is seeded end to end, so a rerun gives the same weights.
#    Drop --arch attention to also train the MLP baselines.
python scripts/train_asamyukta.py --arch attention --seed 42
python scripts/train_samyukta.py --arch attention --seed 42

# 5. Export to ONNX + quantize (writes web/models/*.onnx, classes.json)
python -m src.deploy.export_onnx
python -m src.deploy.quantize

# 6. Build the viniyoga vector index (writes data/kb/chroma/)
python -m src.kb.retrieval

# 7. Run the eval suite
python scripts/eval_all_classifiers.py
python scripts/eval_seeds.py      # retrains seeds 1-4 of each model; about 15 minutes on an M1
python scripts/eval_llm.py
python scripts/eval_latency.py   # needs the server running (step 9) in another terminal

# 8. Serve the frontend
cd web && python -m http.server 8000

# 9. Run the interpretation backend (separate terminal)
uvicorn src.llm.server:app --port 8001

# 10. Run the tests (the LLM and MediaPipe are stubbed or not needed)
pip install -r requirements-dev.txt
pytest
```

Then open `http://localhost:8000`, allow camera access, and hold a mudra in view of the camera. For deploying to Render and Vercel, see [DEPLOY.md](./DEPLOY.md).

**`protobuf`/`mediapipe` import error:** if `import mediapipe` raises `AttributeError: 'MessageFactory' object has no attribute 'GetPrototype'`, the environment contains `protobuf>=5`. Mediapipe requires `protobuf<5,>=4.25.3`, while chromadb's `opentelemetry-proto` dependency requires `>=5`. Run `pip install "protobuf==4.25.3"`. Pip then reports a conflict with `opentelemetry-proto`, which does not affect the training scripts because they do not import chromadb.

## Tech stack

- **Vision:** MediaPipe Hands + Pose (Python for dataset landmark extraction, JS/WASM for live browser inference)
- **Classifiers:** PyTorch (MLP + Transformer-encoder attention), exported to ONNX (opset 17), INT8 dynamic quantization, served with onnxruntime-web
- **Retrieval:** ChromaDB (persistent, cosine similarity) + `all-MiniLM-L6-v2` embeddings through ONNX Runtime, without torch, so the API fits Render's 512 MB free tier
- **LLM:** `openai/gpt-oss-120b` on Groq, OpenAI-compatible streaming API
- **Backend:** FastAPI + sse-starlette (SSE streaming), uvicorn
- **Frontend:** vanilla JS (ES modules), no framework
- **Deploy:** Render (API), Vercel (static frontend)

## Attribution

- Dataset: [Samarth0710/bharatanatyam-mudra-dataset](https://huggingface.co/datasets/Samarth0710/bharatanatyam-mudra-dataset) on Hugging Face.
- Viniyoga knowledge base: drafted with AI assistance from the *Abhinaya Darpana* of Nandikeshvara, then verified by the author against 14+ years of Bharatanatyam training.
