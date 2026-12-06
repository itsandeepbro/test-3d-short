---
name: remotion-ci-rules
description: Permanent rules for rendering Remotion + Three.js videos on GitHub Actions CI runners without H.264 dimension or WebGL errors.
---

# Remotion GitHub Actions CI Rules

Always follow these rules when configuring or running Remotion renders on GitHub Actions (`ubuntu-latest` or any headless Linux CI runner):

1. **Exact Even Dimensions for H.264 (`--scale`):**
   - Never use repeating decimal `--scale` values like `1.33333333` with `--codec h264` (e.g., `1080 * 1.33333333 = 1439.9999964px`, which fails H.264 even-dimension validation).
   - Always ensure `(width * scale)` and `(height * scale)` are **exact even integers** (for example, `--scale 1.5` on `1080x1920` = `1620x2880`, or `--scale 1`).

2. **Headless WebGL for Three.js:**
   - Always pass `--gl=angle` (or `--gl=swangle`) to `npx remotion render` on headless Linux CI runners for Three.js / R3F WebGL scenes.

3. **FFmpeg Post-Processing:**
   - Always run FFmpeg post-processing with `-pix_fmt yuv420p` and `-af "loudnorm=I=-14:TP=-1.5:LRA=11"` before uploading the final MP4 artifact.
