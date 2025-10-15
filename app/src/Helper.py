import os,json
import configparser
from moviepy import VideoFileClip
import soundfile as sf
import numpy as np
import re, io
from pydub import AudioSegment
import yaml
from pypdf import PdfReader
from typing import List, Dict, Union
from pathlib import PosixPath, Path
from bson import ObjectId
from fastapi.encoders import jsonable_encoder
from json_repair import repair_json

from .logger import InfoLogger,ErrorLogger


class Helper:
    def __init__(self):
        self.infoLogger = InfoLogger(__name__)
        self.errorLogger = ErrorLogger("error")
        config = configparser.ConfigParser()
        config.read("config.ini")
        self.temp_chunk_file = config.get("PATH", "temp_chunk_file")
        self.temp_json_file = config.get("PATH", "temp_json_file")
        self.metadata_file = None

    def load_sop_scheduling_yaml(self, file_path):
        '''Loads a YAML file and returns the content as a dictionary.'''
        try:
            with open(file_path, 'r') as stream:
                data = yaml.safe_load(stream)
                points=[item['point'] for item in data.get('sop_checklist', [])]
            return {'points': points}
        except Exception as e:
            self.errorLogger.log(f"Error loading YAML file {file_path}: {e}")
            return {'error': str(e)}
        
    def load_sop_yaml(self, file_path):
        '''Loads a YAML file and returns the content as a dictionary.'''
        try:
            with open(file_path, 'r') as stream:
                data = yaml.safe_load(stream)
                points=[item for item in data.get('sop_checklist', [])]
            return {'points': points}
        except Exception as e:
            self.errorLogger.log(f"Error loading YAML file {file_path}: {e}")
            return {'error': str(e)}
    
    @staticmethod
    def _encode_response(data):
        """Safely encode responses, converting ObjectId -> str for JSON."""
        return jsonable_encoder(data, custom_encoder={ObjectId: str})

    def parse_questionnaire_yaml(self,file_path: str) -> Dict:
        """

        Parses a YAML file containing the business questionnaire.
        """
        print(f"Parsing Questionnaire YAML: {file_path}")
        try:
            with open(file_path, 'r') as stream:
                questionnaire = yaml.safe_load(stream)
            print("Successfully parsed questionnaire.")
            return questionnaire
        except Exception as e:
            print(f"Error parsing YAML {file_path}: {e}")
            return {'error': str(e)}

        
    @staticmethod
    def time_to_seconds(t):
        '''Converts various time formats to seconds.'''
        if isinstance(t, (int, float)):
            return float(t)
        if isinstance(t, str):
            parts = t.split(":")
            try:
                parts = [float(p) for p in parts]
                if len(parts) == 3:
                    return parts[0]*3600 + parts[1]*60 + parts[2]
                elif len(parts) == 2:
                    return parts[0]*60 + parts[1]
                elif len(parts) == 1:
                    return parts[0]
            except Exception:
                pass
        return 0.0

    def video_to_audio(self, video_path):
        '''Converts a video file to audio format.'''
        audio_path = video_path.replace(".mp4", ".wav")
        video = VideoFileClip(video_path)
        video.audio.write_audiofile(audio_path)
        return audio_path

    
    def slice_and_save_audio_librosa(self,audio_info, min_silence_len=1.0, silence_thresh_db=-30,min_length=5.0*60):
        """
        Slices an audio file into chunks based on silence using librosa.
        Args:
            file_path (str): Path to the input audio file.
            output_folder (str): Folder to save the audio chunks.
            min_silence_len (float): Minimum length of silence (in seconds) to split.
            silence_thresh_db (float): Silence threshold in dB.
        """

        y, sr = audio_info

        # Compute short-term energy
        frame_length = int(0.05 * sr)  # 50ms
        hop_length = int(0.025 * sr)   # 25ms
        energy = np.array([
            np.sum(np.abs(y[i:i+frame_length])**2)
            for i in range(0, len(y), hop_length)
        ])
        energy_db = 10 * np.log10(energy + 1e-10)
        silence_mask = energy_db < silence_thresh_db

        # Find silent regions longer than min_silence_len
        silence_samples = int(min_silence_len * sr / hop_length)
        silent_starts = []
        count = 0
        for idx, val in enumerate(silence_mask):
            if val:
                count += 1
            else:
                if count >= silence_samples:
                    silent_starts.append(idx - count)
                count = 0
        # Add last silence if at end
        if count >= silence_samples:
            silent_starts.append(len(silence_mask) - count)

        # Split points in samples
        split_points = [0]
        for idx in silent_starts:
            split_points.append(idx * hop_length)
        split_points.append(len(y))

        updated_split_points=[0]
        temp=0

        # Remove too short chunks
        min_length_samples = sr * min_length

        updated_split_points = [split_points[0]]
        temp_len = 0   # how many samples we’ve accumulated
        temp_start = split_points[0]


        for i in range(len(split_points) - 1):
            start = split_points[i]
            end = split_points[i + 1]
            chunk_len = end - start

            if chunk_len >= min_length_samples:
                # flush any accumulated short chunks
                if temp_len > 0:
                    updated_split_points.append(start)  # close previous merged chunk
                    temp_len = 0
                # keep this big chunk as is
                updated_split_points.append(end)
                temp_start = end
            else:
                # check if adding this small chunk would exceed 5 min
                if temp_len + chunk_len > min_length_samples:
                    # flush what we have so far
                    updated_split_points.append(start)
                    temp_len = chunk_len   # start new accumulation with current chunk
                    temp_start = start
                else:
                    # safe to accumulate
                    temp_len += chunk_len

                # if exactly hits the limit, flush immediately
                if temp_len == min_length_samples:
                    updated_split_points.append(end)
                    temp_len = 0
                    temp_start = end

        # flush trailing accumulator at the end
        if temp_len > 0 and updated_split_points[-1] != split_points[-1]:
            updated_split_points.append(split_points[-1])

        # Save chunks
        chunks_names_list=[]
        chunks_metadata=[]
        for i in range(len(updated_split_points) - 1):
            start = updated_split_points[i]
            end = updated_split_points[i+1]
            chunk = y[start:end]
            chunk_name=f"chunk_{int(round(start/sr,2) *100)}_{int(round(end/sr,2) *100)}.wav"
            chunk_path = os.path.join(self.temp_chunk_file, chunk_name)
            chunk_duration= (end - start) / sr
            chunks_names_list.append([chunk_name,chunk_duration])
            chunks_metadata.append({
                "chunk_name": chunk_name,
                "start_time_s": start/sr,
                "end_time_s": end/sr
                })
            sf.write(chunk_path, chunk, sr)
         # Save metadata as JSON alongside chunks
        self.metadata_file = os.path.join(self.temp_json_file, "chunk_metadata.json")
        self.save_results(chunks_metadata, self.metadata_file)
        self.infoLogger.log(f"Audio split into {len(chunks_names_list)} chunks, metadata saved to {self.metadata_file}")
        return chunks_names_list
        
    
    def save_results(self, results, filename):

        '''Saves the results to a JSON file.'''

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        self.infoLogger.log(f"Results saved to {filename}")

    def merge_results(self,result,all_result,chunk):
        '''Merges the results from the current chunk with the overall results.'''

        # Map chunk start/end times to their respective segments
        with open(self.metadata_file, "r") as f:
            chunk_metadata = json.load(f)
        meta_map = {}
        for meta in chunk_metadata:
            base = os.path.splitext(os.path.basename(meta["chunk_name"]))[0]
            meta_map[base] = (meta["start_time_s"], meta["end_time_s"])
        base = os.path.splitext(os.path.basename(chunk))[0].replace("results_", "")

        start_ms, end_ms = meta_map.get(base, (None, None))

        if isinstance(result, list):
            for seg in result:
                # If segment times are relative, shift to absolute
                if start_ms is not None and end_ms is not None:
                    seg_start = Helper.time_to_seconds(seg.get("start_time", 0))
                    seg_end = Helper.time_to_seconds(seg.get("end_time", 0))
                    # If times are already large (absolute), skip
                    # if seg_end <= (end_ms - start_ms) / 1000.0 + 1:
                    seg["start_time"] = round((start_ms + seg_start), 3)
                    seg["end_time"] = round((start_ms + seg_end ), 3)
                all_result.append(seg)
        elif isinstance(result, dict):
            seg = result
            if start_ms is not None and end_ms is not None:
                seg_start = Helper.time_to_seconds(seg.get("start_time", 0))
                seg_end = Helper.time_to_seconds(seg.get("end_time", 0))
                # if seg_end <= (end_ms - start_ms) / 1000.0 + 1:
                seg["start_time"] = round((start_ms + seg_start), 3)
                seg["end_time"] = round((start_ms + seg_end), 3)
            all_result.append(seg)


        # all_segments = sorted(all_result, key=lambda x: x["start_time"])
        return all_result

    def format_results(self,result):
        '''Formats the results from the current chunks.'''

        # Map chunk start/end times to their respective segments
        temp_chunk = {}
        for r in result:
            temp_chunk.update(r)
        all_result = []
        for chunk, res in temp_chunk.items():
            # print(chunk)
            if "error" in res:
                self.errorLogger.log(f"Error in chunk {chunk}: {res['error']}")
                continue
            all_result = self.merge_results(res, all_result, chunk)
        return all_result
    
    # --- HELPER FUNCTION FOR ROBUST JSON PARSING ---
    # @staticmethod
    # def extract_json_from_text(text: str) -> str:
    #     """
    #     Finds and extracts the first valid JSON block (dict or list) from a string.
    #     Handles markdown code fences (```json ... ```) as well.
    #     """
    #     # First, try to find a JSON block within markdown fences
    #     match = re.search(r"```json\s*([\s\S]*?)\s*```", text)
    #     if match:
    #         return match.group(1)

    #     # If no markdown fence, find the first '{' or '[' and the last '}' or ']'
    #     start_bracket = -1
    #     end_bracket = -1

    #     first_curly = text.find('{')
    #     first_square = text.find('[')

    #     if first_curly == -1 and first_square == -1:
    #         return None  # No JSON object or array found

    #     if first_curly != -1 and (first_square == -1 or first_curly < first_square):
    #         start_bracket = first_curly
    #         end_bracket = text.rfind('}')
    #     else:
    #         start_bracket = first_square
    #         end_bracket = text.rfind(']')

    #     if start_bracket != -1 and end_bracket != -1 and end_bracket > start_bracket:
    #         return text[start_bracket: end_bracket + 1]

    #     return None  # Return None if no valid block is found
    @staticmethod
    def extract_json_from_text(text: str):
        """
        Extracts and repairs the first JSON block (dict or list) from any text.
        Handles markdown fences, malformed JSON, and typical LLM artifacts.
        Returns a Python object if valid, else None.
        """

        # 1️⃣ Look for fenced JSON blocks (```json ... ```)
        match = re.search(r"```json\s*([\s\S]*?)\s*```", text)
        if match:
            json_candidate = match.group(1).strip()
        else:
            # 2️⃣ Otherwise, locate the first {...} or [...]
            first_curly = text.find('{')
            first_square = text.find('[')
            if first_curly == -1 and first_square == -1:
                return None

            if first_curly != -1 and (first_square == -1 or first_curly < first_square):
                start, end = first_curly, text.rfind('}')
            else:
                start, end = first_square, text.rfind(']')

            json_candidate = text[start:end + 1].strip() if start != -1 and end != -1 else None

        if not json_candidate:
            return None

        # 3️⃣ Attempt to repair malformed JSON
        try:
            repaired = repair_json(json_candidate)
        except Exception as e:
            self.errorLogger.log(f"[extract_json_from_text] Repair failed: {e}")
            return None

        # 4️⃣ Validate by parsing
        try:
            return json.loads(repaired)
        except json.JSONDecodeError as e:
            self.errorLogger.log(f"[extract_json_from_text] Still invalid after repair: {e}")
            self.errorLogger.log(f"Snippet: {repaired[:200]}...")
            return None
    
    @staticmethod
    def transition_to_conversion(all_results):

        last_speaker=None
        conversation=""
        for seg in all_results:
            # print(seg)
            speaker = seg.get("speaker", "Unknown")
            transcription = seg.get("transcript_english", "")
            if speaker in ["Agent", "Customer"]:
                if last_speaker != speaker:
                    last_speaker = speaker
                    conversation += f"\n{speaker}:\n"

                conversation+=f"\t{transcription}:\n"

        return conversation
    

    def m4a_to_wav(self, audio_path):
        """
        Convert M4A audio bytes to WAV format bytes.
        
        Args:
            m4a_bytes (bytes): Raw M4A audio file bytes
            """
        wav_path = audio_path.replace(".m4a", ".wav")
        audio = AudioSegment.from_file(audio_path, format="m4a")
        audio.export(wav_path, format="wav")
        return wav_path
    
    
    def calculate_and_update_tokens(self,final_meta_data: Dict) -> Dict:
        """
        Calculates total input, output, and overall tokens from chunks_metadata,
        updates the final_meta_data dictionary with these totals, and returns it.

        Args:
            final_meta_data (Dict): The metadata dictionary containing chunks_metadata.

        Returns:
            Dict: Updated metadata dictionary with total token counts.
        """
        try:
            total_input_tokens = 0
            total_output_tokens = 0
            total_tokens = 0

            chunks_metadata = final_meta_data.get("chunks_metadata", [])
            for chunk_key, chunk_data in chunks_metadata.items():
                total_input_tokens += chunk_data.get("input_tokens", 0)
                total_output_tokens += chunk_data.get("output_tokens", 0)
                total_tokens += chunk_data.get("total_tokens", 0)

            final_meta_data["total_input_token"] = total_input_tokens
            final_meta_data["total_output_token"] = total_output_tokens
            final_meta_data["total_token"] = total_tokens

            self.infoLogger.log(f"Updated metadata with total tokens: Input={total_input_tokens}, Output={total_output_tokens}, Total={total_tokens}")
            return final_meta_data

        except Exception as e:
            self.errorLogger.log(f"Error calculating tokens: {e}")
            return final_meta_data

class FileParser:
    def __init__(self):
        self.infoLogger = InfoLogger(__name__)
        self.errorLogger = ErrorLogger("error")
        config = configparser.ConfigParser()
        config.read("config.ini")
        self.temp_chunk_file = config.get("PATH", "temp_chunk_file")
        self.temp_json_file = config.get("PATH", "temp_json_file")
        self.metadata_file = None

    def parse_sop_pdf(self,file_path: str) -> List[str]:
        """
        Parses a PDF file and extracts text from each page as a list of SOP points.
        Assumes each major point is on a new line or can be reasonably split.
        """
        self.infoLogger.log(f"Parsing SOP PDF: {file_path}")
        try:
            reader = PdfReader(file_path)
            sop_points = []
            for page in reader.pages:
                text = page.extract_text()
                # A simple split by newline. You can use more complex logic if needed.
                points = [p.strip() for p in text.split('\n') if p.strip()]
                sop_points.extend(points)
            self.infoLogger.log(f"Successfully parsed {len(sop_points)} SOP points.")
            return sop_points
        except Exception as e:
            self.errorLogger.log(f"Error parsing PDF {file_path}: {e}")
            return []

    def parse_questionnaire_yaml(self,file_path: str) -> Dict:
        """

        Parses a YAML file containing the business questionnaire.
        """
        self.infoLogger.log(f"Parsing Questionnaire YAML: {file_path}")
        try:
            with open(file_path, 'r') as stream:
                questionnaire = yaml.safe_load(stream)
            self.infoLogger.log("Successfully parsed questionnaire.")
            return questionnaire
        except Exception as e:
            self.errorLogger.log(f"Error parsing YAML {file_path}: {e}")
            return {}


    def transcript_available(self,filename: str, transcript_name: str, output_path: PosixPath) -> Union[None, dict]:
        """
        Checks if the transcript data contains a valid transcript.
        """
        transcript_file = output_path / (Path(filename).stem + f"_{transcript_name}.json")
        self.infoLogger.log ("Checking for existing transcript file at:", transcript_file)
        if not transcript_file.exists():
            return None
        try:
            with open(transcript_file, 'r') as f:
                transcript_data = json.load(f)
            return {
                "transcript_data": transcript_data
            }
        except Exception as e:
            self.errorLogger.log ("File exists but could not be read:", e)
            return None