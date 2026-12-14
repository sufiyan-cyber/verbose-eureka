"""Phase 6 / Priority 4: NVIDIA NIM AI Research Assistant (strictly grounded, never computes math)."""

from stock_intel.ai_assistant.nvidia_client import (
    AIResearchReport,
    AIServiceError,
    NvidiaAIClient,
    NewsAIExplanation,
)

__all__ = ["AIResearchReport", "AIServiceError", "NvidiaAIClient", "NewsAIExplanation"]
