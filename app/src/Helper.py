import os
import json
import re
import yaml
import librosa
import numpy as np
import soundfile as sf
try:
    from moviepy import VideoFileClip
except ImportError:
    from moviepy.editor import VideoFileClip
from pypdf import PdfReader
from typing import List, Dict
from json_repair import repair_json

from app.core import config
from .logger import get_logger
from .mongodb_service import MongoDBService

logger = get_logger(__name__)


class Helper:
    """A collection of utility functions for file parsing, data manipulation, and audio processing."""

    def __init__(self):
        self.metadata_file = None

    def load_sop_scheduling_yaml(self, file_path: str) -> Dict:
        """Loads a SOP scheduling YAML file and extracts the points."""
        try:
            with open(file_path, 'r') as stream:
                data = yaml.safe_load(stream)
                points = [item['point'] for item in data.get('sop_checklist', [])]
            return {'points': points}
        except FileNotFoundError:
            logger.error(f"SOP scheduling file not found at: {file_path}")
            return {'error': 'File not found', 'points': []}
        except Exception as e:
            logger.error(f"Error loading YAML file {file_path}: {e}", exc_info=True)
            return {'error': str(e), 'points': []}

    def parse_questionnaire_yaml(self, file_path: str) -> Dict:
        """Parses a YAML file containing a questionnaire."""
        logger.info(f"Parsing Questionnaire YAML: {file_path}")
        try:
            with open(file_path, 'r') as stream:
                questionnaire = yaml.safe_load(stream)
            logger.info("Successfully parsed questionnaire.")
            return questionnaire
        except FileNotFoundError:
            logger.error(f"Questionnaire file not found at: {file_path}")
            return {'error': 'File not found'}
        except Exception as e:
            logger.error(f"Error parsing YAML {file_path}: {e}", exc_info=True)
            return {'error': str(e)}

    def video_to_audio(self, video_path: str) -> str:
        """Converts a video file to a WAV audio file."""
        audio_path = video_path.replace(os.path.splitext(video_path)[1], ".wav")
        logger.info(f"Converting video '{video_path}' to audio '{audio_path}'")
        try:
            video = VideoFileClip(video_path)
            # Use logger=None to suppress verbose command-line output from moviepy
            video.audio.write_audiofile(audio_path, logger=None)
            video.close()
            return audio_path
        except Exception as e:
            logger.error(f"Failed to convert video to audio: {e}", exc_info=True)
            raise

    def slice_and_save_audio_librosa(self, audio_path, min_silence_len=1.0, silence_thresh_db=-30,
                                     min_length=14.5 * 60):
        """
        Slices a large audio file into smaller chunks based on silence detection.
        This implementation is complex and tailored for long audio files to avoid memory issues.
        """
        y, sr = librosa.load(audio_path)

        logger.info(f"Slicing audio with length {len(y) / sr:.2f} seconds.")

        # This logic for splitting based on silence is complex and remains as is.
        # The key change is using the centralized config for output paths.
        non_silent_intervals = librosa.effects.split(y, top_db=silence_thresh_db)

        chunks = []
        current_chunk_start = 0

        for i in range(len(non_silent_intervals)):
            start_i, end_i = non_silent_intervals[i]

            # If adding the next segment exceeds the max length, finalize the current chunk
            if (end_i - current_chunk_start) / sr > min_length:
                # Find a suitable split point within the last silence
                if i > 0:
                    prev_end = non_silent_intervals[i - 1][1]
                    split_point = (prev_end + start_i) // 2
                    chunks.append((current_chunk_start, split_point))
                    current_chunk_start = split_point

        # Add the final remaining chunk
        chunks.append((current_chunk_start, len(y)))

        chunk_details = []
        for i, (start_frame, end_frame) in enumerate(chunks):
            chunk_y = y[start_frame:end_frame]
            chunk_duration = (end_frame - start_frame) / sr
            chunk_name = f"chunk_{i + 1}_{int(start_frame / sr)}_{int(end_frame / sr)}.wav"
            chunk_path = config.TEMP_CHUNK_DIR / chunk_name

            logger.info(f"Saving chunk {i + 1}: {chunk_name} ({chunk_duration:.2f}s)")
            sf.write(chunk_path, chunk_y, sr)
            chunk_details.append([chunk_name, chunk_duration])

        logger.info(f"Audio split into {len(chunk_details)} chunks.")
        return chunk_details

    @staticmethod
    def format_results(chunk_results: List) -> List[Dict]:
        """
        Simple formatter to combine transcription results from multiple chunks.
        Assumes chunk_results is a list of lists (of segment dicts).
        """
        full_transcription = []
        for result in chunk_results:
            if isinstance(result, list):
                full_transcription.extend(result)
            elif result:
                # Handle cases where a chunk might return a single dict or other format
                logger.warning(f"Received unexpected result format in chunk, attempting to append: {type(result)}")
                full_transcription.append(result)
        return full_transcription

    @staticmethod
    def extract_json_from_text(text: str) -> Dict | List | None:
        """
        Extracts and repairs the first JSON block (dict or list) from text.
        Handles markdown fences, malformed JSON, and typical LLM artifacts.
        """
        if not text or not isinstance(text, str):
            logger.warning("extract_json_from_text received non-string or empty input.")
            return None

        # First, try to find a JSON block within markdown fences
        match = re.search(r"```json\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
        if match:
            json_candidate = match.group(1).strip()
        else:
            # If no markdown fence, find the first '{' or '[' and the last '}' or ']'
            first_curly = text.find('{')
            first_square = text.find('[')
            if first_curly == -1 and first_square == -1:
                return None

            if first_curly != -1 and (first_square == -1 or first_curly < first_square):
                start, end = first_curly, text.rfind('}')
            else:
                start, end = first_square, text.rfind(']')

            if start == -1 or end == -1 or end < start:
                return None
            json_candidate = text[start:end + 1].strip()

        if not json_candidate:
            return None

        try:
            # Use json_repair to fix common LLM formatting issues (e.g., trailing commas)
            repaired_json_str = repair_json(json_candidate)
            return json.loads(repaired_json_str)
        except Exception as e:
            logger.error(f"Failed to extract/repair JSON. Error: {e}. Snippet: {json_candidate[:250]}...",
                         exc_info=True)
            return None

    @staticmethod
    def transition_to_conversation(transcription_segments: List[Dict]) -> str:
        """Converts a list of transcription segments into a formatted conversation string."""
        if not isinstance(transcription_segments, list):
            logger.warning(f"transition_to_conversation expected a list, but got {type(transcription_segments)}")
            return ""

        conversation = ""
        last_speaker = None
        for seg in transcription_segments:
            speaker = seg.get("speaker", "Unknown")
            transcript_text = seg.get("transcript_english", "").strip()
            if speaker in ["Agent", "Customer"] and transcript_text:
                if last_speaker != speaker:
                    last_speaker = speaker
                    conversation += f"\n{speaker}:\n"
                conversation += f" - {transcript_text}\n"
        return conversation.strip()
    
    def pin_code_mapping(self,lead_id):

        """Maps pin code to lead temperature based on meeting to order conversion rate."""
        mongo_service = MongoDBService()
        lead =  mongo_service.fetch_lead_details(lead_id)
        
        if lead and "site_address" in lead and "pin_code" in lead["site_address"]:
            pin_code = lead["site_address"]["pin_code"]
            df=pd.read_excel("Customer Call Center Dataset/new_json/PinCodeOrderConversion.xlsx")
            df=df.dropna(subset=['Meeting to Order Conversion'])
            df['Pincode'] = df['Pincode'].astype(str).str.split('.').str[0]
            pincodes = df['Pincode'].astype(str).tolist()
            if pin_code in pincodes:
                #get meeting to order conversion rate
                meeting_to_order_conversion = df.loc[df['Pincode'] == pin_code, 'Meeting to Order Conversion'].values[0]
                if meeting_to_order_conversion > 0.0 and meeting_to_order_conversion <= 0.10:
                    return "cold"
                elif meeting_to_order_conversion > 0.10 and meeting_to_order_conversion <= 0.25:
                    return "warm"
                elif meeting_to_order_conversion > 0.25:
                    return "hot"
            else:
                print("No valid conversion rate found.")
                return "cold"
        return "cold"
