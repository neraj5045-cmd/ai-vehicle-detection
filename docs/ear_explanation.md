# Eye Aspect Ratio (EAR) — Mathematical Explanation

## Overview

The **Eye Aspect Ratio (EAR)** is a scalar quantity that describes how "open" an eye is, based on the spatial relationship between six landmark points around the eye. It was introduced by **Soukupová and Čech (2016)** in their paper *"Real-Time Eye Blink Detection using Facial Landmarks."*

EAR is computationally inexpensive, rotation-invariant (to a degree), and works remarkably well for real-time blink and drowsiness detection.

---

## The 6 Eye Landmarks

Using dlib's 68-point facial landmark detector, each eye is represented by 6 ordered points:

```
         p2 ---- p3
        /          \
  p1 ---            --- p4
        \          /
         p6 ---- p5
```

| Point | Position | dlib Index (Right Eye) | dlib Index (Left Eye) |
|-------|----------|----------------------|----------------------|
| p1 | Left corner | 36 | 42 |
| p2 | Upper-left | 37 | 43 |
| p3 | Upper-right | 38 | 44 |
| p4 | Right corner | 39 | 45 |
| p5 | Lower-right | 40 | 46 |
| p6 | Lower-left | 41 | 47 |

---

## The Formula

```
EAR = (||p2 - p6|| + ||p3 - p5||) / (2 × ||p1 - p4||)
```

Where `||a - b||` denotes the Euclidean distance between points `a` and `b`.

**Breaking it down:**
- **Numerator:** Sum of two vertical distances across the eye
  - `||p2 - p6||` — distance from upper-left to lower-left
  - `||p3 - p5||` — distance from upper-right to lower-right
- **Denominator:** Twice the horizontal distance (eye width)
  - `2 × ||p1 - p4||` — left corner to right corner

The factor of 2 normalizes the ratio since we sum two vertical measurements but only one horizontal.

---

## Why EAR Works

### 1. Open Eye → Constant EAR (~0.3)
When the eye is open, the vertical distances (p2-p6, p3-p5) are relatively large compared to the horizontal distance. The ratio remains roughly constant regardless of face size or distance from camera.

### 2. Closed Eye → Near-Zero EAR (~0.05)
When the eye closes, the upper and lower eyelid points converge. The vertical distances shrink dramatically while the horizontal distance stays roughly the same, causing EAR to drop.

### 3. Blink vs. Drowsiness
- **Blink:** EAR drops briefly (2–4 frames at 30 FPS) then returns to normal
- **Drowsiness:** EAR stays below threshold for an extended period (20+ frames)

This temporal distinction allows us to count blinks while also detecting prolonged eye closure.

---

## Typical Values

| State | EAR Range |
|-------|-----------|
| Wide open | 0.30 – 0.40 |
| Normal open | 0.25 – 0.30 |
| Half-closed | 0.15 – 0.25 |
| Closed | 0.05 – 0.15 |
| Threshold (default) | **0.25** |

---

## Advantages of EAR

1. **Simple** — One formula, no complex ML model required
2. **Fast** — O(1) computation per eye per frame
3. **Robust** — Works across different face shapes and sizes
4. **Scale-invariant** — Ratio cancels out absolute distances
5. **Real-time** — No lag or buffering needed

## Limitations

1. **Glasses/Sunglasses** — Can interfere with landmark detection
2. **Extreme angles** — Side-facing reduces accuracy
3. **Individual variation** — Some people naturally have smaller EAR
4. **Lighting** — Poor lighting affects landmark detection quality

---

## Reference

Soukupová, T., & Čech, J. (2016). *Real-Time Eye Blink Detection using Facial Landmarks.* 21st Computer Vision Winter Workshop, Rimske Toplice, Slovenia.
