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