import google.generativeai as genai
import json
import os
from dotenv import load_dotenv
import configparser


from .logger import ErrorLogger, InfoLogger

class AudioAnalyticsController:
    def __init__(self):
        # Configure the paths
        self.config = configparser.ConfigParser()
        self.config.read('config.ini')
        self.json_save_path = self.config.get("Paths", "json_save_path") 
        os.makedirs(self.json_save_path, exist_ok=True)

        # Dotenv for configuration
        load_dotenv()
        self.api_key = os.getenv("GENAI_API_KEY")
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel("gemini-2.5-flash")
        self.logger = InfoLogger(__name__)
        self.error_logger = ErrorLogger(__name__)

    def read_audio(self, audio_file):
        try:
            response = genai.upload_file(path=audio_file)
            self.logger.log(f"Audio upload successful")
            return response
        except Exception as e:
            self.error_logger.log(f"Error reading audio: {e}")
            return {"error": str(e)}

    def analyze_audio(self, audio_file,prompt):

        # Generate the content from the prompt and the audio file
        self.info_logger.log("Sending request to Gemini model...")
        try:
            response = self.model.generate_content([prompt, audio_file])
            
            # Extract the JSON string from the response
            json_response = response.text.strip("`json").strip("`").strip()
            
            # Parse the JSON string into a Python object
            all_results = json.loads(json_response)
            self.info_logger.log(f"Received results from Gemini: {all_results}")

        except genai.types.GenerationException as e:
            self.error_logger.log(f"An error occurred with the Gemini API: {e}")
            all_results = None

        except json.JSONDecodeError as e:
            self.error_logger.log(f"Error decoding JSON response from Gemini: {e}")
            self.error_logger.log(f"Received text: {response.text}")
            all_results = None

        # Print all results
        if all_results is not None:
            # Save all_results to a JSON file
            results_path = os.path.join(self.json_save_path, f"all_results.json")
            with open(results_path, "w", encoding="utf-8") as f:
                json.dump(all_results, f, ensure_ascii=False, indent=2)
            # Optionally, return the results as a JSON response
            return all_results
        else:
            return {"error": "No valid results found."}