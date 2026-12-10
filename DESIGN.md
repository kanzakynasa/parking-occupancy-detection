# DESIGN.md: Parking Occupancy Detection (Hybrid ROI + CNN)

## Unslop Direction
- **Product**: Parking slot occupancy monitoring dashboard powered by CCTV frames, OpenCV Region of Interest (ROI) cropping, and PyTorch CNN classification (Custom CNN and MobileNetV2).
- **Character**: Calm, exact, technical (traffic control room instrumentation).
- **World**: CCTV monitoring desks and asphalt parking markings. Quiet graphite neutrals (with a full technical-paper light mode), crisp hairlines, zero decorative glow or hue gradients.
- **Moments**:
  1. Full-frame CCTV canvas carrying real green (available) and red (occupied) slot annotations.
  2. 64x64 ROI patch inspection gallery and model evaluation charts in the Evaluation tab.
- **Signature**: Monospace slot numbering (`#01`..`#100`), live inference status dot, and keyboard shortcut keycaps (`R`, `C`, `Z`, `Esc`).

## Antislop Design Read and Dials
- Reading this as: Technical CCTV Parking Monitoring and Model Evaluation Dashboard for smart-parking operators and reviewers, in a calm instrumentation language.
- Dial: `ENERGY 1 / RHYTHM 2 / MOTION 1`

## Decision Log (R-31)
- **Palette**: Graphite neutral ramp (Dark default for comfortable CCTV viewing; full Light toggle for bright environments) so green and red appear exclusively on real occupancy statuses.
- **Accent**: High-contrast neutral primary CTA (off-white `#ededed` on Dark, ink `#171717` on Light) plus one restrained control blue (`#3b82f6` Dark / `#1d4ed8` Light) reserved for keyboard focus, active selection, and ROI editor boxes.
- **Typography**: `IBM Plex Sans` for neutral technical legibility paired with `IBM Plex Mono` (`tabular-nums`) for telemetry figures, evaluation metrics, and millisecond latency. Weights 400 and 500 (max 600), sentence case throughout.
- **Layout and Rhythm**: Full-viewport app shell (280px control rail + fluid workspace capped at 1480px), asymmetric telemetry summary above one dominant CCTV canvas, followed by filterable ROI patch inspection and a dedicated Evaluation tab.
- **Spacing and Radius**: Strict 4px grid (4, 8, 12, 16, 20, 24, 32). Nested radii: panels `12px`, controls/buttons `8px`, tags/keycaps `6px`.
- **Icons**: Single 16px SVG line icon set (`stroke-width: 1.5`, inheriting text role color) used only where it clarifies an action.
- **Motion**: Single easing curve `cubic-bezier(0.22, 1, 0.36, 1)` at `150ms` on `color`, `background-color`, `border-color`, `opacity`, and `transform` only.
