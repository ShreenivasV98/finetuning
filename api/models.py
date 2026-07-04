from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

class GenerationRequest(BaseModel):
    prompt: str = Field(..., description="The user input prompt.")
    adapter: Optional[str] = Field(None, description="Name of the adapter to swap to. If null, uses base model.")
    max_new_tokens: int = Field(128, ge=1, le=2048, description="Maximum number of tokens to generate.")
    temperature: float = Field(0.7, ge=0.0, le=2.0, description="Sampling temperature.")
    top_p: float = Field(0.9, ge=0.0, le=1.0, description="Nucleus sampling probability.")

class GenerationResponse(BaseModel):
    response: str = Field(..., description="The generated text response.")
    adapter_used: Optional[str] = Field(None, description="The adapter name that was active during generation.")
    generation_time_sec: float = Field(..., description="Total execution time for generating response.")

class LoadAdapterRequest(BaseModel):
    name: str = Field(..., description="Unique name to register the adapter under.")
    path: str = Field(..., description="Local path to the adapter directory containing configuration and safetensors.")
