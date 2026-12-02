// Two-hand slot order, matching training.
//
// src/features/extractor.py puts the hand MediaPipe labels "Left" in slot 0
// and "Right" in slot 1. HandLandmarker returns hands in detection order, so
// they have to be reordered by label before normalizeTwoHands.
//
// The label comes from the hand's appearance in the frame MediaPipe sees: the
// raw (unmirrored) camera frame here, as for the training photos. The CSS
// mirror on the video only affects display. The label also depends on the
// MediaPipe version: tasks-vision 0.10.3 gave the opposite label to Python
// mediapipe 0.10.21 for the same image, so app.js pins the same version as
// training.
//
// If both hands get the same label (training never kept such frames), fall
// back to position: in the training data the "Left"-labelled hand of an
// uncrossed pose sits on the right of the image, so the hand with the larger
// wrist x goes first.

function labelOf(handedness) {
  return handedness && handedness[0] ? handedness[0].categoryName : null;
}

export function orderHandsByHandedness(landmarks, handedness) {
  if (!landmarks || landmarks.length !== 2) return landmarks || [];
  const [a, b] = [labelOf(handedness?.[0]), labelOf(handedness?.[1])];
  if (a === "Right" && b === "Left") return [landmarks[1], landmarks[0]];
  if (a === "Left" && b === "Right") return landmarks;
  return landmarks[0][0].x >= landmarks[1][0].x ? landmarks : [landmarks[1], landmarks[0]];
}
