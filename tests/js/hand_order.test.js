// Run with: node --test "tests/js/*.test.js"   (pytest runs it too, via tests/test_hand_order_js.py)
import { test } from "node:test";
import assert from "node:assert/strict";

import { orderHandsByHandedness } from "../../web/hand_order.js";

const hand = (wristX, tag) => Array.from({ length: 21 }, () => ({ x: wristX, y: 0.5, z: 0, tag }));
const label = (name) => [{ categoryName: name, score: 0.99 }];

test("puts the Left-labelled hand first when detected second", () => {
  // The old code passed hands in detection order, so this returned [right, left].
  const right = hand(0.3, "right"), left = hand(0.7, "left");
  const out = orderHandsByHandedness([right, left], [label("Right"), label("Left")]);
  assert.equal(out[0][0].tag, "left");
  assert.equal(out[1][0].tag, "right");
});

test("keeps the order when Left is already first", () => {
  const left = hand(0.7, "left"), right = hand(0.3, "right");
  const out = orderHandsByHandedness([left, right], [label("Left"), label("Right")]);
  assert.deepEqual(out.map(h => h[0].tag), ["left", "right"]);
});

test("falls back to wrist position when both labels match", () => {
  const a = hand(0.2, "image-left"), b = hand(0.8, "image-right");
  const out = orderHandsByHandedness([a, b], [label("Left"), label("Left")]);
  assert.deepEqual(out.map(h => h[0].tag), ["image-right", "image-left"]);
});

test("passes zero or one hand through unchanged", () => {
  assert.deepEqual(orderHandsByHandedness([], []), []);
  const one = [hand(0.5, "only")];
  assert.equal(orderHandsByHandedness(one, [label("Right")]), one);
});
