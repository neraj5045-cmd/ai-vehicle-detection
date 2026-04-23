# System Flowchart

## Main Detection Pipeline

```mermaid
flowchart TD
    A[Start System] --> B[Initialize Components]
    B --> B1[Load dlib face detector]
    B --> B2[Load shape predictor]
    B --> B3[Init drowsiness monitor]
    B --> B4[Init alarm system]
    B --> B5[Init logger]

    B1 & B2 & B3 & B4 & B5 --> C[Open Webcam]
    C --> D{Camera OK?}
    D -- No --> E[Show Error & Exit]
    D -- Yes --> F[Capture Frame]

    F --> G[Convert to Grayscale]
    G --> H[Detect Faces]
    H --> I{Face Found?}
    I -- No --> F
    I -- Yes --> J[Extract 68 Landmarks]

    J --> K[Get Eye Landmarks]
    J --> L[Get Mouth Landmarks]
    J --> M[Estimate Head Pose]

    K --> N[Calculate EAR]
    L --> O[Calculate MAR]
    M --> P[Calculate Pitch Angle]

    N & O & P --> Q[Update Drowsiness Monitor]

    Q --> R{EAR < Threshold\nfor N frames?}
    R -- Yes --> S[DROWSY ALERT]
    S --> S1[Play Alarm Sound]
    S --> S2[Show Warning Banner]
    S --> S3[Log Event]

    R -- No --> T{MAR > Threshold?}
    T -- Yes --> U[YAWNING ALERT]
    T -- No --> V{Head Nodding?}
    V -- Yes --> W[NOD ALERT]
    V -- No --> X[Status: AWAKE]

    S1 & S2 & S3 & U & W & X --> Y[Draw UI Overlays]
    Y --> Z[Display Frame]
    Z --> AA{Key Press?}
    AA -- q/ESC --> AB[Cleanup & Exit]
    AA -- Other --> F
```

## EAR Calculation Detail

```mermaid
flowchart LR
    A[6 Eye Landmarks] --> B[Compute Vertical Dist 1\np2-p6]
    A --> C[Compute Vertical Dist 2\np3-p5]
    A --> D[Compute Horizontal Dist\np1-p4]
    B & C --> E[Sum Verticals]
    E --> F["EAR = Sum / (2 × Horizontal)"]
    D --> F
    F --> G{EAR < 0.25?}
    G -- Yes --> H[Eye Closed]
    G -- No --> I[Eye Open]
```

## Drowsiness State Machine

```mermaid
stateDiagram-v2
    [*] --> AWAKE
    AWAKE --> DROWSY : EAR < threshold for N frames
    AWAKE --> YAWNING : MAR > threshold for N frames
    AWAKE --> HEAD_NOD : Pitch > threshold for N frames
    DROWSY --> AWAKE : EAR recovers above threshold
    YAWNING --> AWAKE : MAR drops below threshold
    HEAD_NOD --> AWAKE : Head returns to upright
    DROWSY --> DROWSY : Alarm continues
```
