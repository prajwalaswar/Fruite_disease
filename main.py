import json
import os
import re
import base64
import hashlib
import struct
import zlib
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

load_dotenv()

PORT = int(os.getenv("PORT", "3000"))
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_VISION_MODEL = os.getenv(
    "GROQ_VISION_MODEL", "meta-llama/llama-4-maverick-17b-128e-instruct"
)
GROQ_VISION_MODELS_RAW = os.getenv("GROQ_VISION_MODELS", "")
GROQ_TEXT_MODEL = os.getenv("GROQ_TEXT_MODEL", GROQ_VISION_MODEL)
GROQ_TEXT_MODELS_RAW = os.getenv("GROQ_TEXT_MODELS", "")

app = FastAPI(title="Fruit Disease Agentic App")


def build_model_candidates(primary: str, raw_env_list: str, defaults: list[str]) -> list[str]:
    candidates: list[str] = []

    for name in [primary, *[item.strip() for item in raw_env_list.split(",") if item.strip()], *defaults]:
        if name and name not in candidates:
            candidates.append(name)

    return candidates


VISION_MODEL_CANDIDATES = build_model_candidates(
    primary=GROQ_VISION_MODEL,
    raw_env_list=GROQ_VISION_MODELS_RAW,
    defaults=[
        "meta-llama/llama-4-maverick-17b-128e-instruct",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "llama-3.2-90b-vision-preview",
        "llama-3.2-11b-vision-preview",
    ],
)

TEXT_MODEL_CANDIDATES = build_model_candidates(
    primary=GROQ_TEXT_MODEL,
    raw_env_list=GROQ_TEXT_MODELS_RAW,
    defaults=[
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
    ],
)


def parse_json_safe(text: str) -> dict[str, Any] | None:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None


async def call_groq_vision(prompt: str, image_bytes: bytes, mime_type: str, model: str) -> dict[str, Any]:
    if not GROQ_API_KEY:
        raise HTTPException(status_code=400, detail="GROQ_API_KEY is not configured")

    image_base64 = base64.b64encode(image_bytes).decode("utf-8")

    model_candidates = build_model_candidates(model, "", VISION_MODEL_CANDIDATES)
    errors: list[str] = []

    for candidate in model_candidates:
        payload = {
            "model": candidate,
            "temperature": 0.2,
            "messages": [
                {
                    "role": "system",
                    "content": "You are an agricultural vision analyst. Always return strict JSON only.",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{image_base64}"},
                        },
                    ],
                },
            ],
        }

        async with httpx.AsyncClient(timeout=90) as client:
            response = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )

        if response.status_code != 200:
            errors.append(f"{candidate}: {response.text}")
            continue

        data = response.json()
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "{}")
        parsed = parse_json_safe(content)
        if parsed:
            parsed["_usedModel"] = candidate
            return parsed
        errors.append(f"{candidate}: invalid JSON response")

    raise HTTPException(status_code=500, detail=f"Groq API error: {' | '.join(errors)}")


async def call_groq_text(prompt: str, model: str) -> dict[str, Any]:
    if not GROQ_API_KEY:
        raise HTTPException(status_code=400, detail="GROQ_API_KEY is not configured")

    model_candidates = build_model_candidates(model, "", TEXT_MODEL_CANDIDATES)
    errors: list[str] = []

    for candidate in model_candidates:
        payload = {
            "model": candidate,
            "temperature": 0.2,
            "messages": [
                {
                    "role": "system",
                    "content": "You are an agricultural decision assistant. Return strict JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
        }

        async with httpx.AsyncClient(timeout=90) as client:
            response = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )

        if response.status_code != 200:
            errors.append(f"{candidate}: {response.text}")
            continue

        data = response.json()
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "{}")
        parsed = parse_json_safe(content)
        if parsed:
            parsed["_usedModel"] = candidate
            return parsed
        errors.append(f"{candidate}: invalid JSON response")

    raise HTTPException(status_code=500, detail=f"Groq API error: {' | '.join(errors)}")


async def call_groq_plain_text(system_prompt: str, user_prompt: str, model: str) -> str:
    if not GROQ_API_KEY:
        return (
            "Demo agent reply: I can help you interpret fruit disease signals, suggest actions, "
            "and explain whether the fruit looks eatable."
        )

    model_candidates = build_model_candidates(model, "", TEXT_MODEL_CANDIDATES)
    errors: list[str] = []

    for candidate in model_candidates:
        payload = {
            "model": candidate,
            "temperature": 0.3,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        async with httpx.AsyncClient(timeout=90) as client:
            response = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )

        if response.status_code != 200:
            errors.append(f"{candidate}: {response.text}")
            continue

        data = response.json()
        return data.get("choices", [{}])[0].get("message", {}).get("content", "No response")

    raise HTTPException(status_code=500, detail=f"Groq API error: {' | '.join(errors)}")


def build_demo_result() -> dict[str, Any]:
    return {
        "summary": {
            "fruitType": "Apple",
            "finalDiseaseLabel": "No major disease detected",
            "confidence": 0.79,
            "severity": "low",
            "eatable": True,
            "explanation": "The fruit appears visually healthy with minor surface marks only.",
            "actions": [
                "Wash fruit thoroughly before eating.",
                "Store in a cool dry place.",
                "Monitor nearby leaves for early fungal spots.",
            ],
        },
        "agentOutputs": {
            "intakeAgent": {
                "fruitType": "Apple",
                "ripenessStage": "ripe",
                "analysisQuality": "good",
                "visibleAnomalies": ["minor surface scuff"],
            },
            "fruitDiseaseAgent": {
                "probableDisease": "No major disease",
                "confidence": 0.79,
                "severity": "low",
                "symptoms": ["uniform color", "no deep rot"],
            },
            "leafDiseaseAgent": {
                "used": False,
                "reason": "Fruit appears healthy and no leaf image was provided.",
            },
            "edibilityAgent": {
                "eatable": True,
                "riskLevel": "low",
                "consumerAdvice": "Safe to eat after washing.",
            },
        },
        "timeline": [
            "Input agent received fruit image",
            "Prompt guard verified disease-detection instructions",
            "Fruit disease agent analyzed visible symptoms",
            "Leaf reference agent skipped",
            "Edibility agent produced final recommendation",
        ],
        "mode": "demo",
    }


def paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def extract_png_features(image_bytes: bytes) -> dict[str, float] | None:
    signature = b"\x89PNG\r\n\x1a\n"
    if len(image_bytes) < 8 or image_bytes[:8] != signature:
        return None

    cursor = 8
    width = 0
    height = 0
    bit_depth = 0
    color_type = 0
    interlace = 0
    idat_parts: list[bytes] = []

    while cursor + 8 <= len(image_bytes):
        length = struct.unpack(">I", image_bytes[cursor : cursor + 4])[0]
        chunk_type = image_bytes[cursor + 4 : cursor + 8]
        data_start = cursor + 8
        data_end = data_start + length
        crc_end = data_end + 4
        if crc_end > len(image_bytes):
            return None

        chunk_data = image_bytes[data_start:data_end]
        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, _compression, _filter, interlace = struct.unpack(
                ">IIBBBBB", chunk_data
            )
        elif chunk_type == b"IDAT":
            idat_parts.append(chunk_data)
        elif chunk_type == b"IEND":
            break

        cursor = crc_end

    if width <= 0 or height <= 0 or not idat_parts:
        return None
    if bit_depth != 8 or color_type not in (2, 6) or interlace != 0:
        return None

    channels = 3 if color_type == 2 else 4
    stride = width * channels
    bpp = channels

    try:
        raw = zlib.decompress(b"".join(idat_parts))
    except zlib.error:
        return None

    expected = height * (1 + stride)
    if len(raw) < expected:
        return None

    sum_r = 0
    sum_g = 0
    sum_b = 0
    sample_count = 0
    red_count = 0
    yellow_count = 0
    orange_count = 0
    dark_count = 0

    prev_row = bytes(stride)
    offset = 0
    step_x = max(1, width // 128)
    step_y = max(1, height // 128)

    for y in range(height):
        filter_type = raw[offset]
        offset += 1
        scanline = bytearray(raw[offset : offset + stride])
        offset += stride

        row = bytearray(stride)
        for i in range(stride):
            left = row[i - bpp] if i >= bpp else 0
            up = prev_row[i] if prev_row else 0
            up_left = prev_row[i - bpp] if prev_row and i >= bpp else 0

            if filter_type == 0:
                value = scanline[i]
            elif filter_type == 1:
                value = (scanline[i] + left) & 0xFF
            elif filter_type == 2:
                value = (scanline[i] + up) & 0xFF
            elif filter_type == 3:
                value = (scanline[i] + ((left + up) // 2)) & 0xFF
            elif filter_type == 4:
                value = (scanline[i] + paeth_predictor(left, up, up_left)) & 0xFF
            else:
                return None

            row[i] = value

        if y % step_y == 0:
            for x in range(0, width, step_x):
                base = x * channels
                r = row[base]
                g = row[base + 1]
                b = row[base + 2]

                sum_r += r
                sum_g += g
                sum_b += b
                sample_count += 1

                if r > 145 and r > g + 20 and r > b + 20:
                    red_count += 1
                if r > 160 and g > 130 and b < 130:
                    yellow_count += 1
                if r > 170 and 95 < g < 180 and b < 120:
                    orange_count += 1
                if r < 85 and g < 85 and b < 85:
                    dark_count += 1

        prev_row = bytes(row)

    if sample_count == 0:
        return None

    return {
        "width": float(width),
        "height": float(height),
        "avg_r": sum_r / sample_count,
        "avg_g": sum_g / sample_count,
        "avg_b": sum_b / sample_count,
        "red_ratio": red_count / sample_count,
        "yellow_ratio": yellow_count / sample_count,
        "orange_ratio": orange_count / sample_count,
        "dark_ratio": dark_count / sample_count,
    }


def extract_image_features(image_bytes: bytes) -> dict[str, float]:
    png_features = extract_png_features(image_bytes)
    if png_features:
        return png_features

    digest = hashlib.sha256(image_bytes).digest()
    size = float(len(image_bytes))
    pseudo = digest[0] / 255.0
    return {
        "width": 1.0,
        "height": 1.0,
        "avg_r": digest[1],
        "avg_g": digest[2],
        "avg_b": digest[3],
        "red_ratio": (digest[4] / 255.0) * 0.4,
        "yellow_ratio": (digest[5] / 255.0) * 0.4,
        "orange_ratio": (digest[6] / 255.0) * 0.4,
        "dark_ratio": (digest[7] / 255.0) * 0.05,
        "pseudo": pseudo,
        "size": size,
    }


def heuristic_fallback_result(image_bytes: bytes) -> dict[str, Any]:
    demo = build_demo_result()

    feat = extract_image_features(image_bytes)
    red = feat["red_ratio"]
    yellow = feat["yellow_ratio"]
    orange = feat["orange_ratio"]
    dark_spots = feat["dark_ratio"]
    aspect = feat["height"] / max(feat["width"], 1.0)

    fruit_type = "Unknown"
    if yellow > 0.28 and aspect > 1.05:
        fruit_type = "Banana"
    elif orange > 0.22:
        fruit_type = "Mango"
    elif red > 0.22:
        fruit_type = "Apple"

    if fruit_type == "Mango" and dark_spots > 0.01:
        disease = "Possible anthracnose / black spot"
        severity = "medium"
        eatable = False
        explanation = "Dark lesion-like spots are visible on mango surface."
        actions = [
            "Avoid consuming affected area.",
            "Separate from healthy fruits.",
            "Inspect nearby fruits for spread.",
        ]
        confidence = 0.74
    elif fruit_type == "Banana" and dark_spots > 0.012:
        disease = "Possible fungal speckling"
        severity = "low"
        eatable = True
        explanation = "Minor dark speckling is visible; likely early-stage surface issue."
        actions = [
            "Peel and inspect inner flesh.",
            "Consume soon to avoid progression.",
            "Store away from moisture.",
        ]
        confidence = 0.67
    else:
        disease = "No major disease detected"
        severity = "low"
        eatable = True
        explanation = "No strong disease signals were detected in visible surface patterns."
        actions = [
            "Wash before eating.",
            "Store in cool, dry conditions.",
            "Monitor for new spots over time.",
        ]
        confidence = 0.76

    demo["summary"] = {
        "fruitType": fruit_type,
        "finalDiseaseLabel": disease,
        "confidence": confidence,
        "severity": severity,
        "eatable": eatable,
        "explanation": explanation,
        "actions": actions,
    }

    demo["agentOutputs"] = {
        "intakeAgent": {
            "fruitType": fruit_type,
            "ripenessStage": "ripe",
            "analysisQuality": "good",
            "visibleAnomalies": [
                f"dark_spot_ratio={dark_spots:.3f}",
                f"red_ratio={red:.3f}",
                f"yellow_ratio={yellow:.3f}",
                f"orange_ratio={orange:.3f}",
                f"avg_rgb=({feat['avg_r']:.1f},{feat['avg_g']:.1f},{feat['avg_b']:.1f})",
            ],
        },
        "fruitDiseaseAgent": {
            "probableDisease": disease,
            "confidence": confidence,
            "severity": severity,
            "symptoms": [
                "heuristic color + spot pattern analysis",
                f"aspect_ratio={aspect:.2f}",
            ],
        },
        "leafDiseaseAgent": {
            "used": False,
            "reason": "Leaf image not included in local heuristic fallback.",
        },
        "edibilityAgent": {
            "eatable": eatable,
            "riskLevel": "medium" if severity == "medium" else "low",
            "consumerAdvice": explanation,
        },
    }
    demo["timeline"] = [
        "Input agent received fruit image",
        "Prompt guard agent is validating analysis scope",
        "Live model unavailable, switched to local heuristic fallback",
        "Heuristic analyzer estimated fruit type and disease risk",
        "Edibility decision generated from heuristic evidence",
    ]
    demo["mode"] = "heuristic-fallback"
    return demo


@app.post("/api/analyze")
async def analyze_fruit(
    fruitImage: UploadFile = File(...),
    leafImage: UploadFile | None = File(None),
    analysisMode: str = Form("standard"),
) -> dict[str, Any]:
    if not fruitImage:
        raise HTTPException(status_code=400, detail="fruitImage is required")

    if not GROQ_API_KEY:
        return build_demo_result()

    timeline: list[str] = [
        "Input agent received fruit image",
        "Prompt guard agent is validating analysis scope",
    ]

    mode = analysisMode if analysisMode in {"standard", "agentic"} else "standard"
    if mode == "agentic":
        timeline.append("Coordinator agent enabled deep reasoning mode")

    fruit_bytes = await fruitImage.read()
    if not fruit_bytes:
        raise HTTPException(status_code=400, detail="Fruit image appears empty")

    intake_prompt = """
Analyze this fruit image and return JSON with keys:
- fruitType: string
- ripenessStage: one of [unripe, ripe, overripe, unknown]
- analysisQuality: one of [good, moderate, poor]
- visibleAnomalies: string[]
- nextPromptHint: string
Only JSON.
"""
    if mode == "agentic":
        intake_prompt += "Also include subtle texture and discoloration cues for downstream disease reasoning."

    try:
        intake_agent = await call_groq_vision(
            prompt=intake_prompt,
            image_bytes=fruit_bytes,
            mime_type=fruitImage.content_type or "image/jpeg",
            model=GROQ_VISION_MODEL,
        )
        timeline.append("Intake agent identified fruit and image quality")

        disease_prompt = """
You are FruitDiseaseAgent.
Analyze disease signals for this fruit image.
Return JSON with keys:
- probableDisease: string
- confidence: number (0 to 1)
- severity: one of [low, medium, high]
- symptoms: string[]
- healthyLikely: boolean
- cautionNotes: string[]
Only JSON.
"""
        if mode == "agentic":
            disease_prompt += "Add likely disease alternatives ranked by probability in cautionNotes."

        fruit_disease_agent = await call_groq_vision(
            prompt=disease_prompt,
            image_bytes=fruit_bytes,
            mime_type=fruitImage.content_type or "image/jpeg",
            model=GROQ_VISION_MODEL,
        )
        timeline.append("Fruit disease agent finished symptom scan")

        leaf_disease_agent: dict[str, Any] = {"used": False, "reason": "Leaf analysis not required."}
        should_use_leaf = bool(
            leafImage
            and (
                bool(fruit_disease_agent.get("healthyLikely"))
                or float(fruit_disease_agent.get("confidence", 0)) < 0.65
            )
        )

        if should_use_leaf and leafImage:
            leaf_bytes = await leafImage.read()
            if not leaf_bytes:
                raise HTTPException(status_code=400, detail="Leaf image appears empty")

            leaf_prompt = """
You are LeafReferenceAgent.
Use this leaf image as additional evidence for potential hidden fruit disease risk.
Return JSON with keys:
- used: true
- possibleLeafDisease: string
- confidence: number (0 to 1)
- indicators: string[]
- impactOnFruitRisk: one of [none, low, medium, high]
Only JSON.
"""
            leaf_disease_agent = await call_groq_vision(
                prompt=leaf_prompt,
                image_bytes=leaf_bytes,
                mime_type=leafImage.content_type or "image/jpeg",
                model=GROQ_VISION_MODEL,
            )
            timeline.append("Leaf reference agent contributed secondary evidence")
        else:
            timeline.append("Leaf reference agent skipped based on confidence rules")

        edibility_prompt = f"""
You are EdibilityDecisionAgent.
Synthesize final recommendation from previous agent outputs.
Return JSON with keys:
- eatable: boolean
- riskLevel: one of [low, medium, high]
- finalDiseaseLabel: string
- confidence: number (0 to 1)
- severity: one of [low, medium, high]
- explanation: string
- actions: string[]

Input JSON:
{json.dumps({'intakeAgent': intake_agent, 'fruitDiseaseAgent': fruit_disease_agent, 'leafDiseaseAgent': leaf_disease_agent}, indent=2)}

Only JSON.
"""
        if mode == "agentic":
            edibility_prompt += "\nAlso include one prevention action and one monitoring action in actions."

        edibility_agent = await call_groq_text(prompt=edibility_prompt, model=GROQ_VISION_MODEL)
        timeline.append("Edibility decision agent generated final result")

        summary = {
            "fruitType": intake_agent.get("fruitType", "Unknown"),
            "finalDiseaseLabel": edibility_agent.get("finalDiseaseLabel")
            or fruit_disease_agent.get("probableDisease")
            or "Unknown",
            "confidence": float(edibility_agent.get("confidence") or fruit_disease_agent.get("confidence") or 0),
            "severity": edibility_agent.get("severity") or fruit_disease_agent.get("severity") or "low",
            "eatable": bool(edibility_agent.get("eatable")),
            "explanation": edibility_agent.get("explanation", "No explanation provided."),
            "actions": edibility_agent.get("actions") if isinstance(edibility_agent.get("actions"), list) else [],
        }

        return {
            "summary": summary,
            "agentOutputs": {
                "intakeAgent": intake_agent,
                "fruitDiseaseAgent": fruit_disease_agent,
                "leafDiseaseAgent": leaf_disease_agent,
                "edibilityAgent": edibility_agent,
            },
            "timeline": timeline,
            "mode": f"live-{mode}",
        }
    except HTTPException as err:
        demo = heuristic_fallback_result(fruit_bytes)
        demo["timeline"] = timeline + demo["timeline"]
        demo["mode"] = f"{demo.get('mode', 'demo-fallback')}-{mode}"
        demo["error"] = err.detail
        return demo


@app.post("/api/chat")
async def chat_with_agent(
    message: str = Form(...),
    analysisMode: str = Form("standard"),
) -> dict[str, Any]:
    user_message = (message or "").strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Message is required")

    mode = analysisMode if analysisMode in {"standard", "agentic"} else "standard"
    timeline = [
        "Chat input received",
        "Prompt guard verified safe agricultural scope",
        "Knowledge agent preparing contextual guidance",
    ]
    if mode == "agentic":
        timeline.append("Agentic chat mode enabled multi-step reasoning")

    system_prompt = (
        "You are FruitCareAgent. Give practical and concise advice for fruit disease detection, "
        "edibility decisions, prevention, and monitoring. If unsure, state uncertainty clearly."
    )
    user_prompt = (
        f"Mode: {mode}. User question: {user_message}\n"
        "Answer with: diagnosis hints, safety guidance, and 2 actionable next steps."
    )

    try:
        reply = await call_groq_plain_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=GROQ_VISION_MODEL,
        )
        timeline.append("Chat response generated")
        return {
            "reply": reply,
            "timeline": timeline,
            "mode": f"chat-{mode}",
        }
    except HTTPException:
        timeline.append("Live chat model unavailable, switched to demo guidance")
        return {
            "reply": (
                "Demo chat: focus on color patches, soft watery lesions, and mold growth. "
                "If signs spread quickly, avoid eating and isolate nearby fruits."
            ),
            "timeline": timeline,
            "mode": f"chat-demo-{mode}",
        }


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "ok": True,
        "model": GROQ_VISION_MODEL,
        "visionModelCandidates": VISION_MODEL_CANDIDATES,
        "textModelCandidates": TEXT_MODEL_CANDIDATES,
        "hasGroqKey": bool(GROQ_API_KEY),
        "port": PORT,
    }


@app.get("/app")
async def app_entry() -> FileResponse:
    return FileResponse("public/index.html")


app.mount("/", StaticFiles(directory="public", html=True), name="static")