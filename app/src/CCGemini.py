import google.generativeai as genai
import json
import os
from dotenv import load_dotenv
import configparser
from typing import List


from .logger import ErrorLogger, InfoLogger
from .Helper import Helper

# Agent - 01
class AudioAnalyticsController:
    def __init__(self):
        # Configure the paths
        self.config = configparser.ConfigParser()
        self.config.read('config.ini')
        self.json_save_path = self.config.get("PATH", "json_save_path") 
        self.temp_chunk_file = self.config.get("PATH", "temp_chunk_file")
        os.makedirs(self.json_save_path, exist_ok=True)

        # Dotenv for configuration
        load_dotenv()
        self.api_key = os.getenv("GOOGLE_API_KEY")
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel("gemini-2.5-flash")
        self.logger = InfoLogger(__name__)
        self.error_logger = ErrorLogger("error")

    def read_audio(self, audio_file):
        '''Reads audio file and uploads it to Gemini.'''
        try:
            response = genai.upload_file(path=audio_file)
            self.logger.log(f"Audio upload successful")
            return response
        except Exception as e:
            self.error_logger.log(f"Error reading audio: {e}")
            return {"error": str(e)}

    def analyze_audio(self, audio_file,prompt):
        '''Analyzes the audio file using the provided prompt.'''

        # Generate the content from the prompt and the audio file
        self.logger.log("Sending request to Gemini model...")
        try:
            response = self.model.generate_content([prompt, audio_file])
            self.logger.log("Received Gemini Response")

            # Extract the JSON string from the response
            json_response = response.text.strip("`json").strip("`").strip()
            # self.logger.log(f"Extracted JSON response: {json_response}")
            
            # Parse the JSON string into a Python object
            all_results = json.loads(json_response)
            # self.logger.log(f"Received results from Gemini: {all_results}")

    
        except json.JSONDecodeError as e:
            self.error_logger.log(f"Error decoding JSON response from Gemini: {e}")
            self.error_logger.log(f"Received text: {response.text}")
            all_results = None

        except Exception as e:
            self.error_logger.log(f"An error occurred with the Gemini API: {e}")
            all_results = None

        # Print all results
        if all_results is not None:
            # Return the results as a JSON response
            return all_results
        else:
            return {"error": "No valid results found."}
        
    
        
    def multiple_process_analyse_audio(self,chunk,prompt):
        try:
            if chunk.endswith(".wav"):
                audio_file_path = os.path.join(self.temp_chunk_file, chunk)
                audio_data = self.read_audio(audio_file_path)
                results = self.analyze_audio(audio_data, prompt)

        except Exception as e:
            results={"error": str(e)}
            self.error_logger.log(f"Error processing chunk {chunk}: {e}")
        return {chunk: results}
    
# Agent - 02
class AudioAgentController:
    def __init__(self):
        # Configure the paths
        self.config = configparser.ConfigParser()
        self.config.read('config.ini')
        self.json_save_path = self.config.get("PATH", "json_save_path") 
        self.temp_chunk_file = self.config.get("PATH", "temp_chunk_file")
        os.makedirs(self.json_save_path, exist_ok=True)

        # Dotenv for configuration
        load_dotenv()
        self.api_key = os.getenv("GOOGLE_API_KEY")
        genai.configure(api_key=self.api_key)
        self.FLASH_MODEL=os.getenv("FLASH_MODEL")
        self.PRO_MODEL=os.getenv("PRO_MODEL")
        self.infoLogger = InfoLogger(__name__)
        self.errorLogger = ErrorLogger("error")

    async def agent_02a_persona_analyzer(self,transcript_data: dict) -> dict:
        """
        Analyzes the transcript to build a customer persona.
        """
        print("🚀 Executing Agent 02a: Persona Analyzer...")
        model = genai.GenerativeModel(self.FLASH_MODEL)

        prompt = f"""
        Based on the following transcript, generate a JSON object for the customer persona.
        Analyze only the dialogue from the customer.
        The JSON must contain these keys:
        - "price_sensitivity": A rating from 0 (not sensitive) to 5 (very sensitive), with a brief "justification".
        - "quality_sensitivity": A rating from 0 to 5, with a "justification".
        - "technical_proficiency": A rating from 0 (non-technical) to 5 (very technical), with a "justification".
        - "sentiment": Choose one: 'Open', 'Excited', 'Un-excited', 'Rude', 'Not Interested'.
        - "occupation_inference": Infer the occupation if possible ('Business', 'Salaried', 'Other', 'Unknown').
        - "lead_source": Extract how they heard about the company, if mentioned.
        - "brand_impression_pre_call": ('Good', 'Bad', 'Neutral', 'Unknown').

        Transcript:
        {json.dumps(transcript_data, indent=2)}
        """
        try:
            response = await model.generate_content_async(prompt)
            raw_response_text = response.candidates[0].content.parts[0].text

            json_string = Helper.extract_json_from_text(raw_response_text)
            if not json_string:
                raise ValueError("Could not extract a valid JSON object from the model's response.")

            json_response = json.loads(json_string)
            self.infoLogger.log("✅ Agent 02a: Complete.")
            return {"customer_persona": json_response}
        except Exception as e:
            self.errorLogger.log(f"❌ Agent 02a Error: {e}")
            return {"customer_persona": {"error": str(e)}}
    
    async def agent_02b_sop_adherence(self,transcript_data: dict, sop_points: List[str]) -> dict:
        """
        Checks for Script Adherence with a more nuanced evaluation.
        """
        self.infoLogger.log("🚀 Executing Agent 02b: Script Adherence...")
        model = genai.GenerativeModel(self.FLASH_MODEL)

        prompt = f"""
        You are a strict but fair compliance officer. For each Script Point provided below, evaluate the agent's dialogue in the transcript.
        Analyze the INTENT behind the script point, not just the literal words.

        Your output must be a JSON object with a key "sop_adherence_report", which is a list of objects.
        Each object must contain:
        - "sop_point": The script point being checked.
        - "compliance": A string value from one of three options: "Fully Covered", "Partially Covered", or "Not Covered".
        - "evidence": The exact quote(s) from the agent's dialogue that apply. If not covered, this should be null.
        - "commentary": A brief, one-sentence explanation for your rating. For "Partially Covered", explain what was missing. For "Not Covered", state that the topic was not discussed.

        Example for a partial match: If the script says "Introduce yourself and the company" and the agent only says "My name is Alex", the compliance should be "Partially Covered" with commentary explaining the company name was omitted.

        Script Checklist:
        {json.dumps(sop_points)}

        Call Transcript:
        {json.dumps(transcript_data, indent=2)}
        """
        try:
            response = await model.generate_content_async(prompt)
            raw_response_text = response.candidates[0].content.parts[0].text

            json_string = Helper.extract_json_from_text(raw_response_text)
            if not json_string:
                raise ValueError("Could not extract a valid JSON object from the model's response.")

            json_response = json.loads(json_string)
            self.infoLogger.log("✅ Agent 02b: Complete.")
            return json_response
        except Exception as e:
            self.errorLogger.log(f"❌ Agent 02b Error: {e}")
            return {"sop_adherence_report": {"error": str(e)}}

    async def agent_02c_lead_scoring(self,transcript_data: dict, questionnaire: dict) -> dict:
        """
        Scores the lead based on a questionnaire and summarizes call quality.
        """
        self.infoLogger.log("🚀 Executing Agent 02c: Lead Scoring & Quality...")
        model = genai.GenerativeModel(self.FLASH_MODEL)

        prompt = f"""
        You are a sales manager analyzing a sales call. Based on the transcript and the business questionnaire, generate a final analysis.
        The output must be a single JSON object containing "lead_scoring_report" and "call_quality_summary".

        1.  **lead_scoring_report**: A list of objects. For each question in the questionnaire, find the answer in the transcript. Each object must have:
            - "question": The question from the questionnaire.
            - "answered": A boolean (true if an answer was found, false otherwise).
            - "citation": The exact quote from the customer that answers the question. Null if not answered.

        2.  **call_quality_summary**: An object containing:
            - "lead_hotness_score": A percentage from 0-100 on the likelihood to buy, with a "justification".
            - "overall_call_quality": 'Excellent', 'Good', 'Average', or 'Poor'.
            - "overall_lead_quality": 'Hot', 'Warm', or 'Cold'.
            - "greetings_check": Bool (Done/Not-Done).
            - "rapport_building_check":  Bool (Done/Not-Done).
            - "needs_analysis_check":  Bool (Done/Not-Done).
            - "product_recommendation_check":  Bool (Done/Not-Done).
            - "required_follow_up": If the agent promised some information or follow-up.

        Business Questionnaire:
        {json.dumps(questionnaire, indent=2)}

        Call Transcript:
        {json.dumps(transcript_data, indent=2)}
        """
        try:
            response = await model.generate_content_async(prompt)
            raw_response_text = response.candidates[0].content.parts[0].text

            json_string = Helper.extract_json_from_text(raw_response_text)
            if not json_string:
                raise ValueError("Could not extract a valid JSON object from the model's response.")

            json_response = json.loads(json_string)
            self.infoLogger.log("✅ Agent 02c: Complete.")
            return json_response
        except Exception as e:
            self.errorLogger.log(f"❌ Agent 02c Error: {e}")
            return {"lead_scoring_report": {"error": str(e)}, "call_quality_summary": {"error": str(e)}}
        

    async def agent_rag_question_answerer(self,transcript_text: str, question: str) -> dict:
        """
        Answers a specific question based on the provided transcript.
        """
        self.infoLogger.log("🚀 Executing RAG Agent: Answering specific question...")
        model = genai.GenerativeModel(self.FLASH_MODEL)

        prompt = f"""
        You are an intelligent call analysis assistant. Your task is to answer a user's question based *only* on the provided call transcript.
        Do not use any external knowledge. If the answer is not found in the transcript, state that clearly.
        Provide a concise and direct answer.

        --- TRANSCRIPT ---
        {transcript_text}
        --- END TRANSCRIPT ---

        QUESTION: "{question}"

        ANSWER:
        """
        try:
            response = await model.generate_content_async(prompt)
            response_text = response.candidates[0].content.parts[0].text
            self.infoLogger.log("✅ Agent: Complete.")
            return {"answer": response_text}
        except Exception as e:
            self.errorLogger.log(f"❌ RAG Agent Error: {e}")
            return {"answer": f"Sorry, an error occurred while processing your question: {e}"}
