# Product Note — ANPR (Automatic Number Plate Recognition)

## 1. Title and details
- **Product / Module:** ANPR (Automatic Number Plate Recognition)
- **Domain:** Gate Entry / Exit Vehicle Identification
- **Date:** <!-- YYYY-MM-DD -->
- **Owner:** <!-- Name -->

## 2. Objective
Document how ANPR reads vehicle license plates at gate lanes, what operational events it emits, when manual operator review is triggered, and key pain points where NLP/GenAI workflows may assist.

## 3. Concepts
- **What is read:**
  - <!-- Front / rear vehicle registration plate number, state/format pattern, confidence score, camera/lane ID, timestamp, snapshot image -->
- **Events generated:**
  - <!-- Plate captured, booking/permit match, mismatch/unregistered alert, boom barrier open/hold trigger -->
- **Manual review workflow:**
  - <!-- Low OCR confidence, obscured/muddy/damaged plates, character confusion (e.g., 0 vs O, B vs 8, I vs 1), split/multi-line plates -->

## 4. Method
- **Current operational flow:**
  1. <!-- Trigger (loop/radar/camera) -->
  2. <!-- OCR capture & confidence threshold check -->
  3. <!-- Validation against pre-advised/gate appointment system -->
  4. <!-- Exception routing to gate operator / supervisor UI -->
- **Observed pain points:**
  - <!-- Glare, night lighting, rain/mud, non-standard fonts, tailgating, manual correction backlog, unstructured operator remarks -->

## 5. Observations / Application Notes
- **Potential GenAI / NLP opportunities:**
  - <!-- Summarizing shift exception logs, categorizing recurring camera/lane failure notes, assisting operators with structured incident descriptions -->
- **Open questions / follow-ups:**
  - <!-- Add field observations and metric baselines here -->
