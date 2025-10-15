import yaml
import json
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langsmith import traceable

from app.core import config
from .logger import get_logger
from .Helper import Helper

logger = get_logger(__name__)


class LLMService:
    """
    A dedicated service for all Large Language Model (LLM) interactions.
    Uses LangChain wrappers for automatic LangSmith tracing.
    """

    def __init__(self):
        """Initializes the Gemini models and loads prompts from the config file."""
        self.flash_model = ChatGoogleGenerativeAI(
            model=config.GEMINI_FLASH_MODEL,
            temperature=0.1,
            google_api_key=config.GOOGLE_API_KEY
        )
        self.pro_model = ChatGoogleGenerativeAI(
            model=config.GEMINI_PRO_MODEL,
            temperature=0.5,
            google_api_key=config.GOOGLE_API_KEY
        )
        with open(config.PROMPT_FILE, 'r') as f:
            self.prompts = yaml.safe_load(f)

    @traceable(run_type="llm", name="LLM Transcription")
    def transcribe_audio(self, presigned_url: str):
        """
        Transcribes an audio file from a secure, temporary pre-signed URL.
        """
        logger.info(f"Transcribing audio from pre-signed URL...")
        prompt = self.prompts['transcript_prompt']

        try:
            # Gemini can fetch directly from the HTTPS pre-signed URL.
            # LangChain uses the "image_url" key for any media URL.
            message = HumanMessage(
                content=[
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": presigned_url},
                ]
            )
            response = self.flash_model.invoke([message])
            logger.info("Successfully received transcription from Gemini.")
            return Helper.extract_json_from_text(response.content)
        except Exception as e:
            logger.error(f"Error during transcription from pre-signed URL: {e}", exc_info=True)
            raise

    @traceable(name="Agent: Persona Analyzer")
    async def agent_persona_analyzer(self, transcript_text: str, persona_guidelines: dict):
        """Analyzes transcript to build a customer persona."""
        logger.info("Executing Persona Analyzer agent.")
        prompt = self.prompts['persona_analyzer_prompt'].format(
            persona_guidelines=json.dumps(persona_guidelines),
            call_transcript=transcript_text
        )
        try:
            response = await self.flash_model.ainvoke(prompt)
            return {"customer_persona": Helper.extract_json_from_text(response.content)}
        except Exception as e:
            logger.error(f"Error in Persona Analyzer agent: {e}", exc_info=True)
            return {"customer_persona": {"error": str(e)}}

    @traceable(name="Agent: SOP Adherence")
    async def agent_sop_adherence(self, transcript_text: str, sop_points: list):
        """Analyzes transcript for adherence to Standard Operating Procedures."""
        logger.info("Executing SOP Adherence agent.")
        prompt = self.prompts['sop_adherence_prompt'].format(
            sop_checklist=json.dumps(sop_points),
            call_transcript=transcript_text
        )
        try:
            response = await self.flash_model.ainvoke(prompt)
            return Helper.extract_json_from_text(response.content)
        except Exception as e:
            logger.error(f"Error in SOP Adherence agent: {e}", exc_info=True)
            return {"sop_adherence_report": {"error": str(e)}}

    @traceable(name="Agent: Lead Scoring")
    async def agent_lead_scoring(self, transcript_text: str, questionnaire: dict):
        """Scores a lead based on their conversation against a questionnaire."""
        logger.info("Executing Lead Scoring agent.")
        prompt = self.prompts['lead_scoring_prompt'].format(
            questionnaire=json.dumps(questionnaire),
            call_transcript=transcript_text
        )
        try:
            response = await self.flash_model.ainvoke(prompt)
            return Helper.extract_json_from_text(response.content)
        except Exception as e:
            logger.error(f"Error in Lead Scoring agent: {e}", exc_info=True)
            return {"lead_scoring_report": {"error": str(e)}}

    @traceable(name="Agent: RAG Question Answering")
    async def agent_rag_question_answerer(self, transcript_text: str, question: str):
        """Answers a user's question based on the transcript and a reference SOP document."""
        logger.info("Executing RAG Question Answering agent.")
        try:
            with open(config.SOP_PDF_FILE, 'r') as f:  # Assumes config.SOP_PDF_FILE points to a JSON doc
                sop_content = json.load(f)
        except Exception as e:
            logger.error(f"Could not load SOP JSON file for RAG: {e}")
            sop_content = {"error": "SOP data not available."}

        prompt = self.prompts['rag_qa_prompt'].format(
            transcript_text=transcript_text,
            sop_reference=json.dumps(sop_content),
            question=question
        )
        try:
            response = await self.pro_model.ainvoke(prompt)
            return {"answer": response.content}
        except Exception as e:
            logger.error(f"Error in RAG agent: {e}", exc_info=True)
            return {"answer": f"An error occurred while answering the question: {e}"}

