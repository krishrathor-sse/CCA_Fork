import csv
import json
from pprint import pprint
from typing import Dict, Any
from .logger import get_logger

logger = get_logger(__name__)
# --- 1. CONFIGURATION (Based on your "Lead Scoring.csv") ---

# Define the weights for each factor from your "Weightage" row
# This is the "balanced formula" for your solar business.
FACTOR_WEIGHTS = {
    "Purchase Timeline": 1.0,
    "Follow up Timeline": 0.5,
    "Pincode (conversion %)": 1.0,
    "Network Effect": 1.0,
    "Decision Maker availability": 0.5,
    "Market Research": 0.5,
    "Price/Discount": 1.0,
    "Lead creation to meeting done timeline": 1.0,
    "Profession": 0.5,
    "Pincode (meeting to order Conversion %)": 1.0,
    "Cx Age": 0.5
}
# Define pincode conversion thresholds based on your data (e.g., 380055 is 22.89% (Hot), 380026 is 14.21% (Moderate))
HIGH_CONVERSION_THRESHOLD = 20.0  # 20% or higher = Hot
MODERATE_CONVERSION_THRESHOLD = 10.0  # 10% - 19.99% = Moderate


# Below 10% = Cold


# --- 2. HELPER FUNCTIONS (UPDATED FOR JSON) ---

def _load_pincode_data_json(json_file_path: str) -> Dict[str, Any]:
    """Loads the pincode JSON file into a dictionary."""
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data
    except FileNotFoundError:
        print(f"ERROR: Pincode JSON file not found at {json_file_path}")
        return {}
    except json.JSONDecodeError:
        print(f"ERROR: Failed to decode JSON from {json_file_path}")
        return {}
    except Exception as e:
        print(f"ERROR: Failed to load pincode data: {e}")
        return {}


def _score_pincode_factor(pincode: str, pincode_data: Dict[str, Any]) -> Dict[str, Any]:
    """Scores the pincode factor from the loaded JSON data."""
    factor_name = "Pincode (conversion %)"

    # Get the object for the specific pincode
    pincode_entry = pincode_data.get(pincode)
    logger.info(f"Pincode found: {pincode_entry}")

    if not pincode_entry:
        return {"factor": factor_name, "classification": "N/A", "numerical_score": 0.4,
                "citation": "Pincode not in database"}

    # Get the conversion string from the pincode's object
    conversion_str = pincode_entry.get("conversion", "NA")
    logger.info(f"Pincode conversion: {conversion_str}")

    if conversion_str.upper() == 'NA':
        return {"factor": factor_name, "classification": "N/A", "numerical_score": 0.4, "citation": "NA"}

    try:
        # Parse the string (e.g., "22.89%")
        conversion_rate = float(conversion_str.replace('%', ''))
        citation = f"{conversion_rate}%"
        logger.info(f"Pincode citation: {citation} and conversion rate: {conversion_rate}")
    except (ValueError, TypeError):
        logger.error(f"Pincode conversion failed for conversion rate: {conversion_str}")
        # Handle unexpected string formats
        return {"factor": factor_name, "classification": "N/A", "numerical_score": 0.4,
                "citation": f"Invalid data ('{conversion_str}')"}

    # Apply thresholds
    if conversion_rate >= HIGH_CONVERSION_THRESHOLD:
        return {"factor": factor_name, "classification": "High", "numerical_score": 1.0, "citation": citation}
    elif conversion_rate >= MODERATE_CONVERSION_THRESHOLD:
        return {"factor": factor_name, "classification": "Mod", "numerical_score": 0.5, "citation": citation}
    else:
        return {"factor": factor_name, "classification": "Low", "numerical_score": 0.0, "citation": citation}


def _classify_final_score(score_percentage: float) -> str:
    """Classifies the final percentage into Hot, Moderate, or Cold."""
    if score_percentage >= 70:
        return "Hot"
    elif score_percentage >= 40:
        return "Moderate"
    else:
        return "Cold"


# --- 3. MAIN FUNCTION (UPDATED) ---

def add_final_score_to_output(
        llm_output: Dict[str, Any],
        lead_pincode: str,
        path_to_pincode_json: str  # <-- Updated parameter
) -> Dict[str, Any]:
    """
    Takes LLM output and pincode data, adds the pincode score,
    calculates the final weighted score, and returns the updated dictionary.

    Args:
        llm_output: The original dictionary from the LLM's JSON output.
        lead_pincode: The pincode for the current lead (e.g., "380055").
        path_to_pincode_json: The file path to your new pincode JSON file.

    Returns:
        The modified llm_output dictionary with the pincode factor
        and final_lead_score added.
    """
    logger.info(f"Adding final score to output with pincode {lead_pincode}")
    # --- Step 1: Load Pincode Data (using new JSON function) ---
    pincode_data_map = _load_pincode_data_json(path_to_pincode_json)
    if not pincode_data_map:
        print("Warning: Pincode data map is empty. Pincode will be scored as N/A.")

    # --- Step 2: Score the Pincode Factor ---
    pincode_score_object = _score_pincode_factor(lead_pincode, pincode_data_map)

    # --- Step 3: Combine LLM factors with the new pincode factor ---
    if "transcript_based_scoring" not in llm_output or not isinstance(llm_output["transcript_based_scoring"], list):
        print("ERROR: Input JSON is missing 'transcript_based_scoring' list.")
        llm_output["error"] = "Input JSON missing 'transcript_based_scoring' list."
        return llm_output

    all_factors = llm_output["transcript_based_scoring"]

    # Add the new, backend-scored pincode factor
    all_factors.append(pincode_score_object)

    # --- Step 4: Calculate the final weighted score ---
    total_score_achieved = 0.0
    total_weight_applied = 0.0

    for item in all_factors:
        factor_name = item.get("factor")
        numerical_score = item.get("numerical_score", 0.0)
        weight = FACTOR_WEIGHTS.get(factor_name)

        if weight is not None:
            total_score_achieved += (numerical_score * weight)
            total_weight_applied += weight
        else:
            print(f"Warning: No weight found for factor '{factor_name}'. It will be ignored.")

    if total_weight_applied == 0:
        final_score_percentage = 0.0
    else:
        # Normalize score based only on the factors we could find and weigh
        final_score_percentage = (total_score_achieved / total_weight_applied) * 100

    # --- Step 5: Add final score to the top-level JSON ---
    llm_output["final_lead_score"] = {
        "score_percentage": round(final_score_percentage, 2),
        "classification": _classify_final_score(final_score_percentage),
        "weighted_score_achieved": round(total_score_achieved, 2),
        "total_weight_applied": round(total_weight_applied, 2)
    }

    return llm_output


# --- 4. EXAMPLE USAGE ---

if __name__ == "__main__":
    # 1. Your example LLM output
    example_llm_output = {
        "transcript_based_scoring": [
            {
                "factor": "Purchase Timeline",
                "classification": "Hot",
                "numerical_score": 1.0,
                "citation": "I need to get this installed within the same month."
            },
            {
                "factor": "Network effect",
                "classification": "Hot",
                "numerical_score": 1.0,
                "citation": "My friend has a plant from you guys."
            },
            {
                "factor": "Decision Maker availability",
                "classification": "Moderate",
                "numerical_score": 0.5,
                "citation": "I will have to talk with my wife."
            },
            {
                "factor": "Price/Discount",
                "classification": "Hot",
                "numerical_score": 1.0,
                "citation": "What is the best discount you can offer?"
            }
            # Note: 'Follow up Timeline' and 'Market Research' were 'N/A' (0.4)
            # or not mentioned by the LLM in this hypothetical case.
        ]
    }

    # 2. The data for this specific lead
    lead_pincode = "211008"  # This is a "Hot" pincode (22.89% conversion)
    path_to_csv = "/Users/sidhant/PycharmProjects/Contact-Center-Analytics/app/config/pincode_mapping.csv"

    # 3. Run the function
    final_output = add_final_score_to_output(
        llm_output=example_llm_output,
        lead_pincode=lead_pincode,
        path_to_pincode_csv=path_to_csv
    )

    # 4. Print the result
    print("--- FINAL UPDATED JSON OUTPUT ---")
    pprint(final_output)
    print("---------------------------------")

    # Example with a "Cold" pincode
    example_llm_output_2 = {
        "transcript_based_scoring": [
            {
                "factor": "Purchase Timeline",
                "classification": "Moderate",
                "numerical_score": 0.5,
                "citation": "Maybe in a month or two."
            }
        ]
    }
    lead_pincode_2 = "211008"  # This is a "Cold" pincode (9.00% conversion)

    final_output_2 = add_final_score_to_output(
        llm_output=example_llm_output_2,
        lead_pincode=lead_pincode_2,
        path_to_pincode_csv=path_to_csv
    )

    print("\n--- COLD LEAD EXAMPLE ---")
    pprint(final_output_2)
    print("-------------------------")