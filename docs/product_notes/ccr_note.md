# Product Note — CCR (Container Code Recognition)

## 1. Title and details
- **Product / Module:** CCR (Container Code Recognition)
- **Domain:** Terminal / Yard Gate Container Identification
- **Date:** <!-- YYYY-MM-DD -->
- **Owner:** <!-- Name -->

## 2. Objective
Document how CCR captures shipping container identifiers and ISO type codes at terminal gates, what events are produced, how manual verification works, and operational pain points.

## 3. Concepts
- **What is read:**
  - <!-- 11-character ISO 6346 container number (owner code + category + serial + check digit), ISO size/type code (e.g., 45G1, 22G1), multi-angle camera captures, OCR confidence -->
- **Events generated:**
  - <!-- Container detected, ISO check-digit validation pass/fail, gate-in/gate-out EIR (Equipment Interchange Receipt) match, dual-container trailer handling -->
- **Manual review workflow:**
  - <!-- Check-digit failure, rusted/peeling decals, partial occlusion by twistlocks/chassis, vertical vs. horizontal lettering orientation -->

## 4. Method
- **Current operational flow:**
  1. <!-- Portal camera capture across top/left/right/rear angles -->
  2. <!-- Multi-frame OCR fusion & ISO 6346 check-digit verification -->
  3. <!-- Reconciliation with TOS / gate booking -->
  4. <!-- Exception queue for gate clerk verification -->
- **Observed pain points:**
  - <!-- Weather/dust/rust degradation, faded container markings, mismatched twin-20ft reads, high manual-review volume during peak gate hours, free-text exception remarks -->

## 5. Observations / Application Notes
- **Potential GenAI / NLP opportunities:**
  - <!-- Normalizing free-text clerk exception notes, clustering recurring container-read failure modes by lane/camera, automated shift handover summaries -->
- **Open questions / follow-ups:**
  - <!-- Add field observations and metric baselines here -->
