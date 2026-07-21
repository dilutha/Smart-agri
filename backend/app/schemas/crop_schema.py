from pydantic import BaseModel, Field, field_validator


class CropRecommendationRequest(BaseModel):
    farm_id: str
    nitrogen: float = Field(..., ge=0, le=140, description="kg/ha")
    phosphorus: float = Field(..., ge=0, le=145, description="kg/ha")
    potassium: float = Field(..., ge=0, le=205, description="kg/ha")
    temperature: float = Field(..., ge=-10, le=55, description="°C")
    humidity: float = Field(..., ge=0, le=100, description="%")
    ph: float = Field(..., ge=0, le=14)
    rainfall: float = Field(..., ge=0, le=3000, description="mm")

    @field_validator("ph")
    @classmethod
    def validate_ph_range(cls, v: float) -> float:
        # Agronomically, pH outside 3-10 is essentially never valid soil data
        if not (3.0 <= v <= 10.0):
            raise ValueError("pH must be within realistic agricultural range (3-10)")
        return v


class CropRecommendationResponse(BaseModel):
    id: str
    predicted_crop: str
    confidence: float
    feature_importance: dict[str, float]
    shap_explanation: dict[str, float] | None = None
    model_name: str
    explanation_text: str