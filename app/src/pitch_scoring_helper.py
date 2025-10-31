import yaml
import json
from pprint import pprint
from typing import Dict, Any


def load_sop_rubric(rubric_path: str) -> Dict[str, Any]:
    """Loads the pitch_sop_rubric.yaml file."""
    try:
        with open(rubric_path, 'r') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"ERROR: Rubric file not found at {rubric_path}")
        return {}
    except Exception as e:
        print(f"ERROR: Failed to load rubric: {e}")
        return {}


def calculate_pitch_sop_score(
        llm_output: Dict[str, Any],
        rubric_path: str
) -> Dict[str, Any]:
    """
    Calculates the final weighted SOP score based on LLM detection and the rubric.

    Args:
        llm_output: The raw JSON output from the LLM (e.g., {"pitch_sop_detection": {...}}).
        rubric_path: The file path to your "config/pitch_sop_rubric.yaml".

    Returns:
        A detailed, calculated score report.
    """

    # --- 1. Load Rubric and LLM Detection Data ---
    rubric = load_sop_rubric(rubric_path)
    if not rubric:
        return {"error": "Failed to load scoring rubric."}

    detection_data = llm_output.get("pitch_sop_detection")
    if not detection_data:
        return {"error": "LLM output is missing 'pitch_sop_detection' key."}

    final_report = {
        "overall_pitch_score": {},
        "sectional_pitch_scores": []
    }

    total_score_achieved = 0.0
    total_weight_available = 0.0

    # --- 2. Iterate Through Each Section in the Rubric ---
    for section_name, section_details in rubric.items():
        section_weight = section_details.get("section_weightage", 0.0)
        total_weight_available += section_weight

        section_max_score = 0.0
        section_achieved_score = 0.0

        subsection_reports = []

        # Get the LLM's findings for this whole section
        llm_section = detection_data.get(section_name, {})

        # --- 3. Iterate Through Each Sub-Section ---
        for sub_section in section_details.get("sub_sections", []):
            sub_section_name = sub_section.get("sub_section")
            sub_section_weight = sub_section.get("sub_section_weight", 0.0)

            # The maximum score possible for this section is the sum of its parts' weights
            section_max_score += sub_section_weight

            # Get the LLM's 0/1 ("Not Covered" / "Covered")
            covered_status = llm_section.get(sub_section_name, "Not Covered")
            numeric_score = 1 if covered_status == "Covered" else 0

            # Calculate the score for this one subsection
            achieved = numeric_score * sub_section_weight
            section_achieved_score += achieved

            # Add to the detailed report
            subsection_reports.append({
                "sub_section": sub_section_name,
                "weight": sub_section_weight,
                "covered_status": covered_status,
                "score": numeric_score,
                "weighted_score": round(achieved, 2)
            })

        # --- 4. Calculate Section Totals ---
        section_percentage = 0.0
        if section_max_score > 0:
            section_percentage = (section_achieved_score / section_max_score) * 100

        # This is the "final score" for the section, as a percentage (0-100)
        section_score_as_percentage = round(section_percentage, 2)

        # This is the section's final contribution to the *overall* score
        # e.g., (Section Weight 0.5) * (Section Score 80%) = 40
        section_weighted_score = section_score_as_percentage * section_weight
        total_score_achieved += section_weighted_score

        # Add this section's complete report to the list
        final_report["sectional_pitch_scores"].append({
            "section": section_name,
            "section_weight": section_weight,
            "sub_sections": subsection_reports,
            "section_achieved_score": round(section_achieved_score, 2),
            "section_max_score": round(section_max_score, 2),
            "section_score_percentage": section_score_as_percentage
        })

    # --- 5. Calculate Final Overall Score ---
    final_percentage = 0.0
    if total_weight_available > 0:
        # The final percentage is the weighted average of the section percentages
        # (Sum of (Section Weight * Section %)) / (Sum of all Section Weights)
        final_percentage = total_score_achieved / total_weight_available

    final_report["overall_pitch_score"] = {
        "absolute_score": round(total_score_achieved, 2),
        "max_possible_score": round(total_weight_available * 100, 2),  # e.g., 6.75 * 100 = 675
        "final_score_percentage": round(final_percentage, 2)
    }

    return final_report


# --- 6. EXAMPLE USAGE ---
if __name__ == "__main__":

    # 1. Example LLM Output (what your agent_sop_adherence function will return)
    example_llm_json_output = {
        "pitch_sop_detection": {
            "Introduction": {
                "Self Introduction": "Covered",
                "Company Introduction": "Not Covered"
            },
            "Rapport Building &  Probing": {
                "Know the customer": "Not Covered",
                "Need Analysis": "Covered",
                "Customer Awareness & Journey": "Covered"
            },
            "How does solar work?": {
                "Working of Solar plant": "Covered",
                "Calculation of post solar plant installation": "Covered"
            },
            "Why SolarSquare?": {
                "Smart Choice": "Covered",
                "USPs and benefits of Solarsquare": "Covered",
                "Solar Panels/Modules": "Covered",
                "Solar Inverter": "Not Covered",
                "Solar Structure": "Not Covered",
                "Solar wiring/cabling": "Not Covered",
                "Engineering Failures": "Not Covered",
                "Fake Promises": "Not Covered"
            },
            "GoodZero™ Savings Guarantee & Exclusions": {
                "5 years annual mantainance": "Covered",
                "Savings guarantee": "Not Covered",
                "Savings guarantee exclusion": "Not Covered",
                "20% Power boost": "Not Covered",
                "Zero repair and replacement": "Covered"
            },
            "Pricing, closure, followup": {
                "Price disclosure, discounts if applicable": "Covered",
                "Return on Investment": "Covered",
                "Direct & EMI modes of payment": "Covered",
                "Documentation process": "Not Covered"
            }
        }
    }

    # 2. Path to the rubric we defined in Part 1
    #    (You must create this file in your config folder)
    rubric_file_path = "config/pitch_sop_rubric.yaml"

    # 3. Run the calculation
    #    (Make sure you've created the rubric file first!)
    try:
        final_score_report = calculate_pitch_sop_score(example_llm_json_output, rubric_file_path)

        print("--- FINAL PITCH SCORE REPORT ---")
        pprint(final_score_report)
        print("--------------------------------")

    except FileNotFoundError:
        print(f"\nERROR: Could not run example.")
        print(f"Please create the file '{rubric_file_path}' with the YAML content from Part 1.")