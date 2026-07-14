# backend/pipeline.py

import logging
import traceback

from speech_to_text import transcribe_audio
from speech_features import analyze_speech
from agent import run_agents
from rag.rag_pipeline import rag_enhanced_report

logger = logging.getLogger(__name__)


def run_pipeline(audio_file: str):
    # STEP 3: Speech-to-text (critical — must succeed)
    data = transcribe_audio(audio_file)

    # STEP 4: Feature extraction (critical — must succeed)
    results, score, label, wpm, avg_pause = analyze_speech(
        audio_file,
        data["word_segments"]
    )

    pipeline_state = {
        "transcript": data["transcript"],
        "audio_features": {
            "speech_rate": results.get("speech_rate", round(wpm)),
            "pitch_variance": results.get("Pitch Variance"),
            "pause_ratio": results.get("pause_ratio"),
            "energy_level": results.get("energy_level"),
        }
    }

    # STEP 5: Agents (non-critical — return partial results on failure)
    try:
        agent_results = run_agents(pipeline_state)
    except Exception as e:
        logger.error(f"Agent pipeline failed: {e}")
        logger.error(traceback.format_exc())
        agent_results = {
            "error": f"Agent analysis failed: {str(e)}",
            "communication_analysis": {},
            "confidence_emotion_analysis": {},
            "personality_analysis": {},
        }

    # STEP 6: Final report (non-critical — return partial results on failure)
    try:
        final_report = rag_enhanced_report(agent_results)
    except Exception as e:
        logger.error(f"Report generation failed: {e}")
        logger.error(traceback.format_exc())
        final_report = (
            "⚠️ Report generation failed. "
            "The speech analysis and agent results above are still valid.\n\n"
            f"Error: {str(e)}"
        )

    return {
        "transcript": data["transcript"],
        "speech_metrics": results,
        "confidence_score": score,
        "confidence_label": label,
        "agent_results": agent_results,
        "final_report": final_report
    }

