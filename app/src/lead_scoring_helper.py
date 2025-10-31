import json
import yaml  # <-- Make sure to import yaml
from pprint import pprint
from typing import Dict, Any, List
from .logger import get_logger

logger = get_logger(__name__)

# --- 1. CONFIGURATION ---

# Define pincode conversion thresholds
HIGH_CONVERSION_THRESHOLD = 20.0  # 20% or higher = Hot
MODERATE_CONVERSION_THRESHOLD = 10.0  # 10% - 19.99% = Moderate


# Below 10% = Cold


# --- 2. HELPER FUNCTIONS ---

def _load_pincode_data_json(json_file_path: str) -> Dict[str, Any]:
    """Loads the pincode JSON file into a dictionary."""
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data
    except FileNotFoundError:
        logger.error(f"Pincode JSON file not found at {json_file_path}")
        return {}
    except json.JSONDecodeError:
        logger.error(f"Failed to decode JSON from {json_file_path}")
        return {}
    except Exception as e:
        logger.error(f"Failed to load pincode data: {e}")
        return {}


def _load_scoring_rubric(yaml_file_path: str) -> Dict[str, Any]:
    """Loads the main scoring rubric YAML file."""
    try:
        with open(yaml_file_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        return data
    except FileNotFoundError:
        logger.error(f"Scoring rubric file not found at {yaml_file_path}")
        return {}
    except Exception as e:
        logger.error(f"Failed to load scoring rubric: {e}")
        return {}


def _filter_rubric_factors(full_rubric: dict, ai_obtained: int) -> List[dict]:
    """Filters the main rubric for factors matching the 'AI_obtained' flag."""
    if "scoring_factors" not in full_rubric:
        return []

    return [
        factor for factor in full_rubric["scoring_factors"]
        if factor.get("AI_obtained") == ai_obtained
    ]


def _classify_final_score(score_percentage: float) -> str:
    """Classifies the final percentage into Hot, Moderate, or Cold."""
    if score_percentage >= 70:
        return "Hot"
    elif score_percentage >= 40:
        return "Moderate"
    else:
        return "Cold"


# --- 3. BACKEND SCORING FUNCTIONS ---

def _score_pincode_factor(pincode: str, definitions: dict, pincode_data: Dict[str, Any]) -> Dict[str, Any]:
    """Scores the 'Pincode' factor based on JSON data."""
    factor_name = "Pincode (meeting to order Conversion %)"
    pincode_entry = pincode_data.get(pincode)
    logger.info(f"Pincode entry found for {pincode} - {pincode_entry}")

    if not pincode_entry:
        logger.error(f"Pincode entry not found for {pincode}")
        return {"factor": factor_name, "classification": "N/A", "numerical_score": 0.4,
                "citation": "Pincode not in database"}

    conversion_str = pincode_entry.get("conversion", "NA")  # Match your JSON key
    logger.info(f"Pincode conversion for {pincode} - {conversion_str} ({type(conversion_str)})")
    if conversion_str.upper() == 'NA':
        return {"factor": factor_name, "classification": "N/A", "numerical_score": 0.4, "citation": "NA"}

    try:
        conversion_rate = float(conversion_str.replace('%', ''))
        citation = f"{conversion_rate}%"
    except (ValueError, TypeError):
        return {"factor": factor_name, "classification": "N/A", "numerical_score": 0.4,
                "citation": f"Invalid data ('{conversion_str}')"}

    # Apply thresholds
    if conversion_rate >= HIGH_CONVERSION_THRESHOLD:
        return {"factor": factor_name, "classification": definitions["Hot"], "numerical_score": 1.0,
                "citation": citation}
    elif conversion_rate >= MODERATE_CONVERSION_THRESHOLD:
        return {"factor": factor_name, "classification": definitions["Moderate"], "numerical_score": 0.5,
                "citation": citation}
    else:
        return {"factor": factor_name, "classification": definitions["Cold"], "numerical_score": 0.0,
                "citation": citation}


def _score_meeting_timeline_factor(days: int | None, definitions: dict) -> Dict[str, Any]:
    """Scores the 'Lead creation to meeting done timeline' factor."""
    factor_name = "Lead creation to meeting done timeline"
    if days is None:
        return {"factor": factor_name, "classification": "N/A", "numerical_score": 0.4, "citation": None}

    citation = f"{days} days"
    # Use definitions from the CSV: Hot <= 10, Moderate 11-15, Cold > 15
    if days <= 10:
        return {"factor": factor_name, "classification": definitions["Hot"], "numerical_score": 1.0,
                "citation": citation}
    elif days <= 15:
        return {"factor": factor_name, "classification": definitions["Moderate"], "numerical_score": 0.5,
                "citation": citation}
    else:
        return {"factor": factor_name, "classification": definitions["Cold"], "numerical_score": 0.0,
                "citation": citation}


# --- 4. MAIN FUNCTION ---

def calculate_final_lead_score(
        llm_output: Dict[str, Any],
        backend_data: Dict[str, Any],
        path_to_full_rubric: str,
        path_to_pincode_json: str
) -> Dict[str, Any]:
    """
    Takes LLM output (AI_obtained: 1) and backend data,
    scores the backend factors (AI_obtained: 0),
    and calculates the final weighted score.

    Args:
        llm_output: The original dictionary from the LLM's JSON output.
        backend_data: Dict containing lead info, e.g.,
                      {"pincode": "380055", "meeting_timeline_days": 6}
        path_to_full_rubric: File path to "config/transcript_scoring_rubric.yaml"
        path_to_pincode_json: File path to your pincode data JSON.

    Returns:
        The modified llm_output dictionary with all factors
        and the final_lead_score added.
    """
    logger.info(f"Calculating final score for lead...")

    # --- Step 1: Load Rubric and Pincode Data ---
    full_rubric = _load_scoring_rubric(path_to_full_rubric)
    pincode_data_map = _load_pincode_data_json(path_to_pincode_json)

    if "scoring_factors" not in full_rubric:
        return {"error": "Full scoring rubric is empty or invalid."}

    # --- Step 2: Get factors from LLM and check for errors ---
    if "transcript_based_scoring" not in llm_output or not isinstance(llm_output["transcript_based_scoring"], list):
        logger.error("Input JSON is missing 'transcript_based_scoring' list.")
        llm_output["error"] = "Input JSON missing 'transcript_based_scoring' list."
        return llm_output

    # This is the list of AI-scored factors
    all_scored_factors = llm_output["transcript_based_scoring"]

    # --- Step 3: Get and score backend factors (AI_obtained: 0) ---
    backend_factors_to_score = _filter_rubric_factors(full_rubric, ai_obtained=0)

    for factor in backend_factors_to_score:
        factor_name = factor["factor"]
        definitions = factor["definitions"]

        scored_object = None
        if factor_name == "Pincode (meeting to order Conversion %)":
            scored_object = _score_pincode_factor(
                backend_data.get("pincode"),
                definitions,
                pincode_data_map
            )
        elif factor_name == "Lead creation to meeting done timeline":
            scored_object = _score_meeting_timeline_factor(
                backend_data.get("meeting_timeline_days"),
                definitions
            )

        if scored_object:
            all_scored_factors.append(scored_object)
        else:
            logger.warning(f"No scoring logic found for backend factor: {factor_name}")

    # --- Step 4: Calculate the final weighted score ---
    total_score_achieved = 0.0
    total_weight_applied = 0.0

    # Build a simple weight map from the full rubric
    # We do this to ensure we use the 'weight' from the single source of truth
    factor_weights_map = {
        f["factor"]: f["weight"] for f in full_rubric["scoring_factors"]
    }

    for item in all_scored_factors:
        factor_name = item.get("factor")
        numerical_score = item.get("numerical_score", 0.0)
        weight = factor_weights_map.get(factor_name)

        if weight is not None:
            total_score_achieved += (numerical_score * weight)
            total_weight_applied += weight
        else:
            logger.warning(f"No weight found for factor '{factor_name}'. It will be ignored.")

    if total_weight_applied == 0:
        final_score_percentage = 0.0
    else:
        final_score_percentage = (total_score_achieved / total_weight_applied) * 100

    # --- Step 5: Add final score to the top-level JSON ---
    llm_output["final_lead_score"] = {
        "score_percentage": round(final_score_percentage, 2),
        "classification": _classify_final_score(final_score_percentage),
        "weighted_score_achieved": round(total_score_achieved, 2),
        "total_weight_applied": round(total_weight_applied, 2)
    }

    # 'transcript_based_scoring' list was updated by reference
    return llm_output