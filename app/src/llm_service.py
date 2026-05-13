import yaml
import json
import os
from datetime import datetime, timezone
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langsmith import traceable
from typing import Dict, Any, List
# --- Imports provided by you ---
from app.core import config
from .logger import get_logger
from .Helper import Helper
from .lead_scoring_helper import calculate_final_lead_score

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
            "agent_coaching_rubric": config.AGENT_COACHING_RUBRIC_FILE,
            "reviewer_nudges_rubric": config.REVIEWER_NUDGES_RUBRIC_FILE,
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

    def _cohort_tag_whitelist(self) -> Dict[str, set]:
        rub = self.rubrics.get("reviewer_nudges_rubric") or {}
        cohort_map: Dict[str, set] = {}
        for c in rub.get("cohorts_qualified_no_close", []) or []:
            if not isinstance(c, dict):
                continue
            ck = c.get("cohort_key")
            if not ck:
                continue
            cohort_map[ck] = {
                t["id"] for t in (c.get("tags") or [])
                if isinstance(t, dict) and t.get("id")
            }
        return cohort_map

    def _sanitize_reviewer_nudges_inner(self, block: Dict[str, Any]) -> Dict[str, Any]:
        """Drop tags outside YAML whitelist; normalize required keys for storage."""
        rub = self.rubrics.get("reviewer_nudges_rubric") or {}
        allowed_outcomes = {
            o["id"] for o in rub.get("meeting_outcomes", [])
            if isinstance(o, dict) and o.get("id")
        }
        allowed_nq = {
            t["id"] for t in rub.get("not_qualified_tags", []) or []
            if isinstance(t, dict) and t.get("id")
        }
        cohort_tag_map = self._cohort_tag_whitelist()
        warnings: List[str] = []

        outcome = block.get("meeting_outcome")
        if outcome not in allowed_outcomes:
            if outcome is not None:
                warnings.append(f"invalid_meeting_outcome:{outcome}")
            outcome = "not_qualified"

        conf = block.get("outcome_confidence", "medium")
        if conf not in ("low", "medium", "high"):
            warnings.append("invalid_outcome_confidence")
            conf = "medium"

        rationale = str(block.get("outcome_rationale") or "")[:500]
        preview = str(block.get("nudges_preview") or "")[:200]

        def _clean_tag_item(item: Any) -> Dict[str, Any]:
            if not isinstance(item, dict):
                return {}
            tid = item.get("id")
            rs = str(item.get("rationale_snippet") or "")[:500]
            cites = item.get("citations") or []
            if not isinstance(cites, list):
                cites = []
            cites_out = [str(c) for c in cites if c is not None][:5]
            return {"id": tid, "rationale_snippet": rs, "citations": cites_out}

        not_qualified_tags: List[Dict[str, Any]] = []
        for item in block.get("not_qualified_tags") or []:
            cleaned = _clean_tag_item(item)
            tid = cleaned.get("id")
            if not tid or tid not in allowed_nq:
                if tid:
                    warnings.append(f"dropped_nq_tag:{tid}")
                continue
            not_qualified_tags.append(cleaned)

        qnc_in = block.get("qualified_no_close")
        qualified_no_close: Any = None
        if outcome == "qualified_no_close":
            if isinstance(qnc_in, dict):
                ck = qnc_in.get("cohort_key")
                if ck not in cohort_tag_map:
                    if ck is not None:
                        warnings.append(f"invalid_cohort_key:{ck}")
                    ck = None
                allowed_tags = cohort_tag_map.get(ck, set()) if ck else set()
                cohort_tags: List[Dict[str, Any]] = []
                for item in qnc_in.get("cohort_tags") or []:
                    cleaned = _clean_tag_item(item)
                    tid = cleaned.get("id")
                    if not tid or tid not in allowed_tags:
                        if tid:
                            warnings.append(f"dropped_cohort_tag:{tid}")
                        continue
                    cohort_tags.append(cleaned)
                qualified_no_close = {"cohort_key": ck, "cohort_tags": cohort_tags}
            else:
                warnings.append("missing_qualified_no_close_object")
                qualified_no_close = {"cohort_key": None, "cohort_tags": []}
        else:
            if qnc_in not in (None, {}):
                warnings.append("qualified_no_close_ignored_for_outcome")

        if outcome in ("closed_won", "qualified_no_close"):
            not_qualified_tags = []

        meta = block.get("model_meta")
        if not isinstance(meta, dict):
            meta = {}

        out = {
            "version": str(block.get("version") or "1"),
            "meeting_outcome": outcome,
            "outcome_confidence": conf,
            "outcome_rationale": rationale,
            "nudges_preview": preview,
            "not_qualified_tags": not_qualified_tags,
            "qualified_no_close": qualified_no_close,
            "model_meta": meta,
        }
        if warnings:
            out["validation_warnings"] = warnings
        return out

    def _filter_rubric_factors(self, full_rubric: dict, ai_obtained: int) -> dict:
        """
        Filters the main lead scoring rubric to get only the factors
        that match the 'AI_obtained' flag.
        """
        if "scoring_factors" not in full_rubric:
            return {"scoring_factors": []}

        filtered_factors = [
            factor for factor in full_rubric["scoring_factors"]
            if factor.get("AI_obtained") == ai_obtained
        ]

        return {"scoring_factors": filtered_factors}

    def _calculate_pitch_sop_score(self, llm_output: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculates the final weighted SOP score based on LLM detection and the loaded rubric.
        """

        # 1. Load Rubric and LLM Detection Data
        # We load the rubric from memory (self.rubrics) instead of re-reading the file
        rubric = self.rubrics.get("pitch_sop_rubric")
        if not rubric:
            logger.error("SOP Scoring failed: 'pitch_sop_rubric' not found in memory.")
            return {"error": "Failed to load scoring rubric from memory."}

        detection_data = llm_output.get("pitch_sop_detection")
        if not detection_data:
            return {"error": "LLM output is missing 'pitch_sop_detection' key."}

        final_report = {
            "overall_pitch_score": {},
            "sectional_pitch_scores": []
        }

        total_score_achieved = 0.0
        total_weight_available = 0.0

        # 2. Iterate Through Each Section in the Rubric
        for section_name, section_details in rubric.items():
            section_weight = section_details.get("section_weightage", 0.0)
            total_weight_available += section_weight

            section_max_score = 0.0
            section_achieved_score = 0.0
            subsection_reports = []

            llm_section = detection_data.get(section_name, {})

            # 3. Iterate Through Each Sub-Section
            for sub_section in section_details.get("sub_sections", []):
                sub_section_name = sub_section.get("sub_section")
                sub_section_weight = sub_section.get("sub_section_weight", 0.0)

                section_max_score += sub_section_weight

                covered_status = llm_section.get(sub_section_name, "Not Covered")
                numeric_score = 1 if covered_status == "Covered" else 0

                achieved = numeric_score * sub_section_weight
                section_achieved_score += achieved

                subsection_reports.append({
                    "sub_section": sub_section_name,
                    "weight": sub_section_weight,
                    "covered_status": covered_status,
                    "score": numeric_score,
                    "weighted_score": round(achieved, 2)
                })

            # 4. Calculate Section Totals
            section_percentage = 0.0
            if section_max_score > 0:
                section_percentage = (section_achieved_score / section_max_score) * 100

            section_score_as_percentage = round(section_percentage, 2)

            section_weighted_score = section_score_as_percentage * section_weight
            total_score_achieved += section_weighted_score

            final_report["sectional_pitch_scores"].append({
                "section": section_name,
                "section_weight": section_weight,
                "sub_sections": subsection_reports,
                "section_achieved_score": round(section_achieved_score, 2),
                "section_max_score": round(section_max_score, 2),
                "section_score_percentage": section_score_as_percentage
            })

        # 5. Calculate Final Overall Score
        final_percentage = 0.0
        if total_weight_available > 0:
            final_percentage = total_score_achieved / total_weight_available

        final_report["overall_pitch_score"] = {
            "absolute_score": round(total_score_achieved, 2),
            "max_possible_score": round(total_weight_available * 100, 2),
            "final_score_percentage": round(final_percentage, 2)
        }

        return final_report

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
            llm_output = Helper.extract_json_from_text(response.content)

            if "error" in str(llm_output):
                logger.error(f"Error in SOP Adherence LLM detection step: {llm_output}")
                return {"error": f"LLM detection failed: {llm_output}"}

            logger.info("LLM detection complete. Calculating final SOP score.")

            # Call the private method to perform the weighted calculation
            final_score_report = self._calculate_pitch_sop_score(llm_output)

            return final_score_report

        except Exception as e:
            logger.error(f"Error in SOP Adherence agent: {e}", exc_info=True)
            # Return error in the new expected format
            return {"sop_adherence_report": [{"error": str(e)}]}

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
            rubric_yaml = self.rubrics['transcript_scoring_rubric']
            ai_specific_rubric = self._filter_rubric_factors(rubric_yaml, ai_obtained=1)
            rubric_string = yaml.dump(ai_specific_rubric)

            # Format the prompt in one step
            prompt = prompt_template.format(
                transcript_rubric=rubric_string,
                call_transcript=transcript_text
            )

            response = await self.flash_model.ainvoke(prompt)

            # Return the direct JSON output, which matches your new format
            llm_response = Helper.extract_json_from_text(response.content)
            # llm_response = add_final_score_to_output(
            #     llm_output=llm_response,
            #     lead_pincode=pincode,
            #     path_to_pincode_json=config.PINCODE_FILE
            # )
            llm_response = calculate_final_lead_score(
                    llm_output=llm_response,
                    backend_data={
                        "pincode": pincode,
                        "meeting_timeline_days": 6 # This is "Hot"
                    },
                    path_to_full_rubric=config.LEAD_SCORING_RUBRIC_FILE,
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

    @traceable(name="Agent: Coaching Report")
    async def agent_coaching_report(self, transcript_text: str):
        """Analyzes transcript for agent soft skills and coaching opportunities."""
        logger.info("Executing Agent Coaching Report agent.")
        try:
            # Use the new prompt key
            prompt_template = self.prompts['agent_coaching_prompt']
            # Use the new rubric key
            rubric_string = yaml.dump(self.rubrics['agent_coaching_rubric'])

            # Format the prompt in one step
            prompt = prompt_template.format(
                coaching_rubric=rubric_string,
                call_transcript=transcript_text
            )

            response = await self.flash_model.ainvoke(prompt)
            return Helper.extract_json_from_text(response.content)
        except Exception as e:
            logger.error(f"Error in Agent Coaching Report agent: {e}", exc_info=True)
            # Return the error in the new JSON structure
            return {"agent_coaching_report": {"coaching_events": [{"error": str(e)}]}}

    @traceable(name="Agent: Reviewer Nudges v1")
    async def reviewer_nudges_analyzer(self, transcript_text: str) -> Dict[str, Any]:
        """Structured reviewer nudges: meeting outcome + whitelisted tags (v1 subset)."""
        logger.info("Executing Reviewer Nudges v1 agent.")
        rub = self.rubrics.get("reviewer_nudges_rubric")
        if not rub:
            logger.error("reviewer_nudges_rubric missing or empty.")
            return {
                "reviewer_nudges_v1": {
                    "version": "1",
                    "error": "reviewer_nudges_rubric not loaded",
                }
            }

        prompt_template = self.prompts.get("reviewer_nudges_prompt")
        if not prompt_template:
            logger.error("reviewer_nudges_prompt missing from prompt file.")
            return {
                "reviewer_nudges_v1": {
                    "version": "1",
                    "error": "reviewer_nudges_prompt missing",
                }
            }

        try:
            rubric_string = yaml.dump(rub)
            prompt = prompt_template.format(
                reviewer_nudges_rubric=rubric_string,
                call_transcript=transcript_text,
            )
            response = await self.flash_model.ainvoke(prompt)
            parsed = Helper.extract_json_from_text(response.content)
            if not isinstance(parsed, dict):
                return {"reviewer_nudges_v1": {"version": "1", "error": "invalid_llm_json"}}

            block = parsed.get("reviewer_nudges_v1")
            if block is None and any(
                k in parsed for k in ("meeting_outcome", "qualified_no_close", "not_qualified_tags")
            ):
                block = parsed
            if not isinstance(block, dict):
                return {"reviewer_nudges_v1": {"version": "1", "error": "missing_reviewer_nudges_v1_key"}}

            inner = self._sanitize_reviewer_nudges_inner(block)
            nq_n = len(inner.get("not_qualified_tags") or [])
            qnc = inner.get("qualified_no_close")
            ct = 0
            if isinstance(qnc, dict):
                ct = len(qnc.get("cohort_tags") or [])
            meta = dict(inner.get("model_meta") or {})
            meta["sanitized_at_utc"] = datetime.now(timezone.utc).isoformat()
            meta["validated_tag_count"] = nq_n + ct
            inner["model_meta"] = meta
            return {"reviewer_nudges_v1": inner}
        except Exception as e:
            logger.error(f"Error in Reviewer Nudges v1 agent: {e}", exc_info=True)
            return {"reviewer_nudges_v1": {"version": "1", "error": str(e)}}