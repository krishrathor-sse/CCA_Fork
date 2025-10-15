import google.generativeai as genai
import json
import os
from dotenv import load_dotenv
import configparser
from typing import List

import traceback
import sys
import yaml


from .logger import ErrorLogger, InfoLogger
from .Helper import Helper,FileParser

# Agent - 01
class AudioAnalyticsController:
    def __init__(self):
        # Configure the paths
        self.config = configparser.ConfigParser()
        self.config.read('config.ini')
        self.temp_chunk_file = self.config.get("PATH", "temp_chunk_file")

        # Dotenv for configuration
        load_dotenv()
        self.api_key = os.getenv("GOOGLE_API_KEY")
        self.model=os.getenv("FLASH_MODEL")
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(self.model)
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
            meta_data={}
            response = self.model.generate_content([prompt, audio_file])
            meta_data={
                "input_prompt": prompt,
                "input_tokens": response.usage_metadata.prompt_token_count,
                "output_tokens": response.usage_metadata.candidates_token_count,
                "total_tokens": response.usage_metadata.total_token_count
            }

            response_text=response.candidates[0].content.parts[0].text
            self.logger.log("Received Gemini Response")

            # Extract the JSON string from the response
            all_results = Helper.extract_json_from_text(response_text)
            # self.logger.log(f"Extracted JSON response: {json_response}")
            
            # Parse the JSON string into a Python object
            # all_results = json.loads(json_response)
            # self.logger.log(f"Received results from Gemini: {all_results}")

    
        except json.JSONDecodeError as e:
            self.error_logger.log(f"Error decoding JSON response from Gemini: {e}")
            self.error_logger.log(f"Received text: {response_text}")
            all_results = None

        except Exception as e:
            traceback_string = traceback.format_exc()
            exc_type, exc_value, exc_traceback = sys.exc_info()
   
            self.error_logger.log(f"An error occurred with the Gemini API: {traceback_string}")
            all_results = None

        # Print all results
        if all_results is not None:
            # Return the results as a JSON response
            return all_results,meta_data
        else:
            return {"error": "No valid results found."},meta_data
        
    
        
    def multiple_process_analyse_audio(self,chunk,prompt):
        try:
            if chunk.endswith(".wav"):
                audio_file_path = os.path.join(self.temp_chunk_file, chunk)
                audio_data = self.read_audio(audio_file_path)
                results,meta_data = self.analyze_audio(audio_data, prompt)

        except Exception as e:
            results={"error": str(e)}
            self.error_logger.log(f"Error processing chunk {chunk}: {e}")
        return ({chunk: results},{chunk: meta_data})
    
# Agent - 02
class AudioAgentController:
    def __init__(self):
        # Configure the paths
        self.config = configparser.ConfigParser()
        self.config.read('config.ini')
        self.temp_chunk_file = self.config.get("PATH", "temp_chunk_file")

        # Dotenv for configuration
        load_dotenv()
        self.api_key = os.getenv("GOOGLE_API_KEY")
        genai.configure(api_key=self.api_key)
        self.FLASH_MODEL=os.getenv("FLASH_MODEL")
        self.PRO_MODEL=os.getenv("PRO_MODEL")
        self.infoLogger = InfoLogger(__name__)
        self.errorLogger = ErrorLogger("error")

    async def agent_02a_persona_analyzer(self,transcript_data: dict,persona_guidelines: dict) -> tuple:
        """
        Analyzes the transcript to build a customer persona.
        """
        print("🚀 Executing Agent 02a: Persona Analyzer...")
        model = genai.GenerativeModel(self.FLASH_MODEL)
        prompt_file = self.config.get("FILE", "prompt_file")
        with open(prompt_file, 'r') as f:
            prompts = yaml.safe_load(f)

        prompt = f"""
                    {prompts['persona_analyzer_prompt']}
                    Data:
                    
                        "call_transcript": {transcript_data}
            """
        try:
            response = await model.generate_content_async(prompt)
            meta_data={
                "input_prompt": prompt,
                "input_tokens": response.usage_metadata.prompt_token_count,
                "output_tokens": response.usage_metadata.candidates_token_count,
                "total_tokens": response.usage_metadata.total_token_count
            }
            raw_response_text = response.candidates[0].content.parts[0].text

            json_response = Helper.extract_json_from_text(raw_response_text)
            if not json_response:
                raise ValueError("Could not extract a valid JSON object from the model's response.")

            # json_response = json.loads(json_string)
            self.infoLogger.log("✅ Agent 02a: Complete.")
            return {"customer_persona": json_response},{"agent_02a_persona_analyzer_meta": meta_data}
        except Exception as e:
            self.errorLogger.log(f"❌ Agent 02a Error: {e}")
            return {"customer_persona": {"error": str(e)}},{"agent_02a_persona_analyzer_meta": meta_data}
    
    async def agent_02b_sop_adherence(self,transcript_data: dict, sop_points: List[str]) -> tuple:
        """
        Checks for Script Adherence with a more nuanced evaluation.
        """
        self.infoLogger.log("🚀 Executing Agent 02b: Script Adherence...")
        model = genai.GenerativeModel(self.FLASH_MODEL)
        prompt_file = self.config.get("FILE", "prompt_file")
        with open(prompt_file, 'r') as f:
            prompts = yaml.safe_load(f)

        prompt = f"""
        {prompts['sop_adherence_prompt']}
        Script Checklist:
        {json.dumps(sop_points)}

        Call Transcript:
        {json.dumps(transcript_data, indent=2)}
        
        """
        try:
            response = await model.generate_content_async(prompt)
            meta_data={
                "input_prompt": prompt,
                "input_tokens": response.usage_metadata.prompt_token_count,
                "output_tokens": response.usage_metadata.candidates_token_count,
                "total_tokens": response.usage_metadata.total_token_count
            }
            raw_response_text = response.candidates[0].content.parts[0].text

            json_response = Helper.extract_json_from_text(raw_response_text)
            if not json_response:
                raise ValueError("Could not extract a valid JSON object from the model's response.")

            # json_response = json.loads(json_string)
            self.infoLogger.log("✅ Agent 02b: Complete.")
            return json_response,{"agent_02b_sop_adherence_meta": meta_data}
        except Exception as e:
            self.errorLogger.log(f"❌ Agent 02b Error: {e}")
            return {"sop_adherence_report": {"error": str(e)}},{"agent_02b_sop_adherence_meta": meta_data}

    async def agent_02c_lead_scoring(self,transcript_data: dict, questionnaire: dict) -> tuple:
        """
        Scores the lead based on a questionnaire and summarizes call quality.
        """
        self.infoLogger.log("🚀 Executing Agent 02c: Lead Scoring & Quality...")
        model = genai.GenerativeModel(self.FLASH_MODEL)

        prompt_file = self.config.get("FILE", "prompt_file")
        with open(prompt_file, 'r') as f:
            prompts = yaml.safe_load(f)

        prompt = f"""
        {prompts['lead_scoring_prompt']}
         Business Questionnaire:
            {json.dumps(questionnaire, indent=2)}

            Call Transcript:
            {json.dumps(transcript_data, indent=2)}
                """
        try:
            response = await model.generate_content_async(prompt)
            meta_data={
                "input_prompt": prompt,
                "input_tokens": response.usage_metadata.prompt_token_count,
                "output_tokens": response.usage_metadata.candidates_token_count,
                "total_tokens": response.usage_metadata.total_token_count
            }
            raw_response_text = response.candidates[0].content.parts[0].text

            json_response = Helper.extract_json_from_text(raw_response_text)
            if not json_response:
                raise ValueError("Could not extract a valid JSON object from the model's response.")

            # json_response = json.loads(json_string)
            self.infoLogger.log("✅ Agent 02c: Complete.")
            return json_response,{"agent_02c_lead_scoring_meta": meta_data}
        except Exception as e:
            self.errorLogger.log(f"❌ Agent 02c Error: {e}")
            return {"lead_scoring_report": {"error": str(e)}, "call_quality_summary": {"error": str(e)}},{"agent_02c_lead_scoring_meta": meta_data}
        

    async def agent_rag_question_answerer(self,transcript_text: str, question: str) -> tuple:
        """
        Answers a specific question based on the provided transcript.
        """
        self.infoLogger.log("🚀 Executing RAG Agent: Answering specific question...")
        model = genai.GenerativeModel(self.FLASH_MODEL)
        helper = FileParser()
        pdf_file= self.config.get("FILE", "sop_pdf_file")

        prompt_file = self.config.get("FILE", "prompt_file")
        # sop_pdf = helper.parse_sop_pdf(pdf_file)
        with open(pdf_file, 'r') as f:
            sop_pdf = json.load(f)
        print(sop_pdf)
        with open(prompt_file, 'r') as f:
            prompts = yaml.safe_load(f)

        prompt = f"""
        {prompts['rag_qa_prompt']}
        --- TRANSCRIPT ---
        {transcript_text}
        --- END TRANSCRIPT ---
        --- SOP REFERENCE ---
        {sop_pdf}
        --- END SOP REFERENCE ---
        QUESTION: "{question}"
        
        ANSWER:
        """
        try:
            response = await model.generate_content_async(prompt)
            meta_data={
                "input_prompt": prompt,
                "input_tokens": response.usage_metadata.prompt_token_count,
                "output_tokens": response.usage_metadata.candidates_token_count,
                "total_tokens": response.usage_metadata.total_token_count
            }
            response_text = response.candidates[0].content.parts[0].text
            self.infoLogger.log("✅ Agent: Complete.")
            return {"answer": response_text},{"rag_qa_meta": meta_data}
        except Exception as e:
            self.errorLogger.log(f"❌ RAG Agent Error: {e}")
            return {"answer": f"Sorry, an error occurred while processing your question: {e}"},{"rag_qa_meta": meta_data}
