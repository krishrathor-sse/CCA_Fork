import os,json
import configparser
from moviepy import VideoFileClip
# from pydub.silence import split_on_silence
# from pydub import AudioSegment

import soundfile as sf
import numpy as np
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

    # ########## Extra code just for back up #############
    # def slice_and_save_audio_at_least_min_length(self,
    #     audio, 
    #     output_folder=None,
    #     min_chunk_len_ms=5 * 60 * 1000
    # ):
    #     """
    #     Slices an audio file into chunks of at least a minimum length.

    #     Args:
    #         file_path (str): The path to the input audio file.
    #         output_folder (str): The path to the folder where chunks will be saved.
    #         silence_thresh_db (int): The volume threshold below which audio is considered silent.
    #     """
    #     # Create the output folder if it doesn't exist
    #     if output_folder is None:
    #         output_folder = self.temp_chunk_file
    #     if not os.path.exists(output_folder):
    #         os.makedirs(output_folder)
    #         print(f"Created folder: {output_folder}")

    #     # Step 1: Split the audio on silence
    #     print("Splitting audio on silence...")
    #     silent_split_chunks = split_on_silence(
    #             audio,
    #             min_silence_len=2000,  # 2 sec
    #             silence_thresh=-30,    # adjust depending on audio
    #             keep_silence=True
    #         )

    #     # Step 2: Combine chunks to meet the minimum length requirement
    #     print("Combining chunks to meet minimum length...")
    #     combined_chunks = []
    #     cumulative_time = 0
    #     current_chunk = AudioSegment.empty()
        
    #     for chunk in silent_split_chunks:
    #         # If the current combined chunk is already long enough,
    #         # or if the new chunk plus the current one will exceed the minimum,
    #         # then finalize the current chunk and start a new one.
    #         if len(current_chunk) > 0 and (len(current_chunk) + len(chunk) > min_chunk_len_ms):
    #             combined_chunks.append(current_chunk)
    #             current_chunk = chunk
    #         else:
    #             current_chunk += chunk
                
    #     # Add the last combined chunk to the list
    #     if len(current_chunk) > 0:
    #         combined_chunks.append(current_chunk)

    #     # Step 3: Export the final chunks to the folder
    #     chunk_metadata = []
    #     chunk_names_list = []
    #     print("Exporting final chunks...")
    #     for i, chunk in enumerate(combined_chunks):
    #         start_time = cumulative_time
    #         end_time = start_time + len(chunk)  # use exact ms length
    #         cumulative_time = end_time          # update for next chunk

    #         chunk_name = f"{self.temp_chunk_file}/chunk_{start_time}_{end_time}.wav"
    #         chunk_names_list.append(f"chunk_{start_time}_{end_time}.wav")

    #         chunk_metadata.append({
    #             "chunk_name": chunk_name,
    #             "start_time_ms": start_time,
    #             "end_time_ms": end_time
    #         })

    #         chunk.export(chunk_name,format="wav")

    #     # Save metadata as JSON alongside chunks
    #     self.metadata_file = os.path.join(self.temp_json_file, "chunk_metadata.json")
    #     self.save_results(chunk_metadata, self.metadata_file)
    #     self.infoLogger.log(f"Audio split into {len(combined_chunks)} chunks, metadata saved to {self.metadata_file}")
    #     return chunk_names_list
    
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
            chunks_names_list.append(chunk_name)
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
                    seg["start_time"] = round((start_ms + seg_start * 1000) / 1000, 3)
                    seg["end_time"] = round((start_ms + seg_end * 1000) / 1000, 3)
                all_result.append(seg)
        elif isinstance(result, dict):
            seg = result
            if start_ms is not None and end_ms is not None:
                seg_start = Helper.time_to_seconds(seg.get("start_time", 0))
                seg_end = Helper.time_to_seconds(seg.get("end_time", 0))
                # if seg_end <= (end_ms - start_ms) / 1000.0 + 1:
                seg["start_time"] = round((start_ms + seg_start * 1000) / 1000, 3)
                seg["end_time"] = round((start_ms + seg_end * 1000) / 1000, 3)
            all_result.append(seg)


        all_segments = sorted(all_result, key=lambda x: x["start_time"])
        return all_segments

    def format_results(self,result):
        '''Formats the results from the current chunks.'''

        # Map chunk start/end times to their respective segments
        all_result = []
        for r in result:
            for chunk, res in r.items():
                if "error" in res:
                    self.errorLogger.log(f"Error in chunk {chunk}: {res['error']}")
                    continue
                self.merge_results(res, all_result, chunk)
        return all_result