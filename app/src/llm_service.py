import yaml
import json
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langsmith import traceable

# --- Imports provided by you ---
from app.core import config
from .logger import get_logger
from .Helper import Helper
from .lead_scoring_helper import add_final_score_to_output

logger = get_logger(__name__)

class LLMService:
    """
    A dedicated service for all Large Language Model (LLM) interactions.
    Uses LangChain wrappers for automatic LangSmith tracing.
    """

    def __init__(self):
        """Initializes the Gemini models and loads all prompts and rubrics from config."""
        logger.info("Initializing LLMService...")
        self.flash_model = ChatGoogleGenerativeAI(
            model=config.GEMINI_FLASH_MODEL,
            temperature=0.3,
            google_api_key=config.GOOGLE_API_KEY
        )
        self.pro_model = ChatGoogleGenerativeAI(
            model=config.GEMINI_PRO_MODEL,
            temperature=0.5,
            google_api_key=config.GOOGLE_API_KEY
        )

        # Load all prompts from the main prompts.yaml file
        try:
            with open(config.PROMPT_FILE, 'r') as f:
                self.prompts = yaml.safe_load(f)
            logger.info(f"Successfully loaded prompts from {config.PROMPT_FILE}")
        except Exception as e:
            logger.critical(f"Failed to load prompts file: {e}", exc_info=True)
            self.prompts = {}  # Prevent crash, but agents will fail

        # Load all rubrics from their respective YAML files
        self.rubrics = self._load_all_rubrics()
        logger.info("LLMService initialized successfully.")

    def _load_all_rubrics(self) -> dict:
        """Helper to load all rubric YAMLs into a single dictionary."""
        rubric_data = {}

        # --- NOTE: You MUST add these paths to your config.py file ---
        rubric_files = {
            "transcript_scoring_rubric": config.LEAD_SCORING_RUBRIC_FILE,
            "customer_persona_rubric": config.CX_PERSONA_RUBRIC_FILE,
            "pitch_sop_rubric": config.PITCH_SOP_RUBRIC_FILE,
        }

        for key, file_path in rubric_files.items():
            try:
                with open(file_path, 'r') as f:
                    rubric_data[key] = yaml.safe_load(f)
                logger.info(f"Successfully loaded rubric: {file_path}")
            except Exception as e:
                logger.error(f"Failed to load rubric {key} from {file_path}: {e}", exc_info=True)
                rubric_data[key] = {}  # Prevent crash

        return rubric_data

    # --- UNCHANGED METHOD ---
    @traceable(run_type="llm", name="LLM Transcription")
    def transcribe_audio(self, presigned_url: str):
        """
        Transcribes an audio file from a secure, temporary pre-signed URL.
        """
        logger.info(f"Transcribing audio from pre-signed URL...")
        # Note: Assumes 'transcript_prompt' is in your prompts.yaml
        prompt = self.prompts['transcript_prompt']

        try:
            message = HumanMessage(
                content=[
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": presigned_url},
                ]
            )
            response = self.flash_model.invoke([message])
            logger.info("Successfully received transcription from Gemini.")
            transcription_response = Helper.extract_json_from_text(response.content)
            return transcription_response
        except Exception as e:
            logger.error(f"Error during transcription from pre-signed URL: {e}", exc_info=True)
            raise

    # --- REFACTORED AGENT ---
    @traceable(name="Agent: Persona Analyzer")
    async def agent_persona_analyzer(self, transcript_text: str, persona_guidelines: dict = None):
        """Analyzes transcript to build a customer persona using a dynamic YAML rubric."""
        logger.info("Executing Persona Analyzer agent.")
        if persona_guidelines:
            logger.warning("`persona_guidelines` argument is deprecated. Using YAML rubric instead.")

        try:
            # Use the new prompt key from your prompts.yaml
            prompt_template = self.prompts['customer_persona_prompt']
            # Load the corresponding rubric from memory
            rubric_string = yaml.dump(self.rubrics['customer_persona_rubric'])

            # Format the prompt in one step
            prompt = prompt_template.format(
                customer_persona_rubric=rubric_string,
                call_transcript=transcript_text
            )

            response = await self.flash_model.ainvoke(prompt)
            # Return the direct JSON output, which matches your new format
            return Helper.extract_json_from_text(response.content)
        except Exception as e:
            logger.error(f"Error in Persona Analyzer agent: {e}", exc_info=True)
            # Return error in the new expected format
            return {"customer_persona_profile": {"error": str(e)}}

    # --- REFACTORED AGENT ---
    @traceable(name="Agent: SOP Adherence")
    async def agent_sop_adherence(self, transcript_text: str, sop_points: list = None):
        """Analyzes transcript for adherence to a dynamic YAML SOP rubric."""
        logger.info("Executing SOP Adherence agent.")
        if sop_points:
            logger.warning("`sop_points` argument is deprecated. Using YAML rubric instead.")

        try:
            # Use the new prompt key from your prompts.yaml
            prompt_template = self.prompts['pitch_sop_prompt']
            # Load the corresponding rubric from memory
            rubric_string = yaml.dump(self.rubrics['pitch_sop_rubric'])

            # Format the prompt in one step
            prompt = prompt_template.format(
                sop_rubric=rubric_string,
                call_transcript=transcript_text
            )

            response = await self.flash_model.ainvoke(prompt)
            # Return the direct JSON output, which matches your new format
            return Helper.extract_json_from_text(response.content)
        except Exception as e:
            logger.error(f"Error in SOP Adherence agent: {e}", exc_info=True)
            # Return error in the new expected format
            return {"sop_adherence_report": [{"error": str(e)}]}

    # --- REFACTORED AGENT ---
    @traceable(name="Agent: Lead Scoring")
    async def agent_lead_scoring(self, transcript_text: str, pincode: str = "000000", questionnaire: dict = None):
        """Scores a lead based on a dynamic YAML rubric (transcript factors only)."""
        logger.info("Executing Lead Scoring agent.")
        if questionnaire is not None:
            logger.warning("`questionnaire` argument is deprecated. Using YAML rubric instead.")

        try:
            # Use the new prompt key from your prompts.yaml
            prompt_template = self.prompts['lead_scoring_prompt']
            # Load the corresponding rubric from memory
            rubric_string = yaml.dump(self.rubrics['transcript_scoring_rubric'])

            # Format the prompt in one step
            prompt = prompt_template.format(
                transcript_rubric=rubric_string,
                call_transcript=transcript_text
            )

            response = await self.flash_model.ainvoke(prompt)

            # Return the direct JSON output, which matches your new format
            llm_response = Helper.extract_json_from_text(response.content)
            llm_response = add_final_score_to_output(
                llm_output=llm_response,
                lead_pincode=pincode,
                path_to_pincode_json=config.PINCODE_FILE
            )
            return llm_response
        except Exception as e:
            logger.error(f"Error in Lead Scoring agent: {e}", exc_info=True)
            # Return error in the new expected format
            return {"transcript_based_scoring": [{"error": str(e)}]}

    # --- UNCHANGED METHOD ---
    @traceable(name="Agent: RAG Question Answering")
    async def agent_rag_question_answerer(self, transcript_text: str, question: str):
        """Answers a user's question based on the transcript and a reference SOP document."""
        logger.info("Executing RAG Question Answering agent.")
        try:
            # Note: Assumes 'SOP_PDF_FILE' path is in your config.py
            with open(config.SOP_PDF_FILE, 'r') as f:  # Assumes config.SOP_PDF_FILE points to a JSON doc
                sop_content = json.load(f)
        except Exception as e:
            logger.error(f"Could not load SOP JSON file for RAG: {e}")
            sop_content = {"error": "SOP data not available."}

        # Note: Assumes 'rag_qa_prompt' is in your prompts.yaml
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