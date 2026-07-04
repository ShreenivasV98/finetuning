import os
import time
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
import torch

from api.models import GenerationRequest, GenerationResponse, LoadAdapterRequest
from api.adapter_registry import AdapterRegistry
from api.middleware import (
    PrometheusMiddleware, 
    INFERENCE_LATENCY, 
    TOKENS_GENERATED, 
    ADAPTER_SWAP_COUNT
)
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

app = FastAPI(
    title="LLM-Surgery Inference Server",
    description="FastAPI serving layer supporting dynamic O(1) LoRA adapter hot-swapping on CPU/GPU",
    version="0.1.0"
)

# Add performance middleware
app.add_middleware(PrometheusMiddleware)

# Initialize registry at startup
# Default to Phi-3-mini-4k-instruct to run easily on CPU out-of-the-box
BASE_MODEL = os.getenv("BASE_MODEL_NAME", "microsoft/Phi-3-mini-4k-instruct")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

registry = None

@app.on_event("startup")
def startup_event():
    global registry
    registry = AdapterRegistry(base_model_id=BASE_MODEL, device=DEVICE)
    # Check if there are any adapters to register in outputs/
    if os.path.exists("outputs"):
        for item in os.listdir("outputs"):
            potential_adapter = os.path.join("outputs", item, "adapter")
            if os.path.exists(os.path.join(potential_adapter, "adapter_config.json")):
                registry.register_adapter(item, potential_adapter)

@app.post("/generate", response_model=GenerationResponse)
def generate_text(request: GenerationRequest):
    """
    Dynamically swaps the active LoRA adapter, runs inference, and returns output.
    """
    global registry
    if registry is None:
        raise HTTPException(status_code=503, detail="Model registry is initializing.")

    adapter_name = request.adapter
    
    # 1. Swap/Set Adapter
    try:
        if adapter_name:
            # Check if this adapter is different from currently active
            if registry.active_adapter != adapter_name:
                ADAPTER_SWAP_COUNT.labels(adapter=adapter_name).inc()
            registry.set_adapter(adapter_name)
        else:
            registry.set_adapter(None)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to load or set adapter '{adapter_name}': {str(e)}")

    # 2. Run Tokenizer and Model
    model, tokenizer = registry.get_model_and_tokenizer()
    
    start_time = time.perf_counter()
    inputs = tokenizer(request.prompt, return_tensors="pt").to(DEVICE)
    
    # Track latency using Prometheus Histogram context
    label = adapter_name if adapter_name else "base_model"
    with INFERENCE_LATENCY.labels(adapter=label).time():
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                do_sample=request.temperature > 0.0,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id
            )
            
    latency = time.perf_counter() - start_time
    
    # Decode only the newly generated tokens
    input_len = inputs["input_ids"].shape[1]
    gen_tokens = outputs[0][input_len:]
    response_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
    
    # Track throughput metrics
    num_generated_tokens = len(gen_tokens)
    TOKENS_GENERATED.labels(adapter=label).inc(num_generated_tokens)

    return GenerationResponse(
        response=response_text,
        adapter_used=adapter_name,
        generation_time_sec=round(latency, 4)
    )

@app.get("/adapters")
def list_adapters():
    """Lists registered and loaded adapters."""
    global registry
    if registry is None:
        raise HTTPException(status_code=503, detail="Model registry is initializing.")
    return registry.list_adapters()

@app.post("/adapters/load")
def register_and_load_adapter(request: LoadAdapterRequest):
    """Registers and pre-loads a new adapter from disk."""
    global registry
    if registry is None:
        raise HTTPException(status_code=503, detail="Model registry is initializing.")
    try:
        registry.register_adapter(request.name, request.path)
        # Pre-load it into memory
        registry.load_adapter_into_memory(request.name)
        return {"status": "success", "message": f"Adapter '{request.name}' loaded successfully."}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/metrics")
def get_prometheus_metrics():
    """Prometheus scrapable metrics endpoint."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.get("/", response_class=HTMLResponse)
def index_page():
    """Welcome dashboard interface."""
    return """
    <html>
        <head>
            <title>LLM-Surgery serving layer</title>
            <style>
                body { background-color: #0b0f19; color: #f3f4f6; font-family: sans-serif; display: flex; flex-direction: column; align-items: center; justify-content: center; height: 100vh; margin: 0; }
                h1 { color: #6366f1; }
                p { color: #9ca3af; }
                a { color: #10b981; text-decoration: none; border: 1px solid #10b981; padding: 10px 20px; border-radius: 5px; margin-top: 20px; }
                a:hover { background-color: #10b981; color: #0b0f19; }
            </style>
        </head>
        <body>
            <h1>🔬 LLM-Surgery Serving Layer</h1>
            <p>The Fast API Inference engine is running successfully.</p>
            <p>Hot-swappable adapter registry initialized.</p>
            <a href="/docs">View API Documentation</a>
        </body>
    </html>
    """
