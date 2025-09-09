import os,json
import configparser
from moviepy import VideoFileClip
from pydub.silence import split_on_silence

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
        audio_path = video_path.replace(".mp4", ".wav")
        video = VideoFileClip(video_path)
        video.audio.write_audiofile(audio_path)
        return audio_path

    def split_audio(self, audio):
        # audio = AudioSegment.from_file(audio_path)
        chunks = split_on_silence(
            audio,
            min_silence_len=2000,  # 2 sec
            silence_thresh=-30,    # adjust depending on audio
            keep_silence=True
        )

        chunk_metadata = []
        cumulative_time = 0  # track start time in ms

        for i, chunk in enumerate(chunks):
            start_time = cumulative_time
            end_time = start_time + len(chunk)  # use exact ms length
            cumulative_time = end_time          # update for next chunk

            chunk_name = f"{self.temp_chunk_file}/chunk_{start_time}_{end_time}.wav"

            chunk_metadata.append({
                "chunk_name": chunk_name,
                "start_time_ms": start_time,
                "end_time_ms": end_time
            })

            chunk.export(chunk_name,format="wav")

        # Save metadata as JSON alongside chunks
        self.metadata_file = os.path.join(self.temp_json_file, "chunk_metadata.json")
        self.save_results(chunk_metadata, self.metadata_file)
        self.infoLogger.log(f"Audio split into {len(chunks)} chunks, metadata saved to {self.metadata_file}")
        return 
    
    def save_results(self, results, filename):

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        self.infoLogger.log(f"Results saved to {filename}")

    def merge_results(self,result,all_result,chunk):

        # Map chunk start/end times to their respective segments
        with open(self.metadata_file, "r") as f:
            chunk_metadata = json.load(f)
        meta_map = {}
        for meta in chunk_metadata:
            base = os.path.splitext(os.path.basename(meta["chunk_name"]))[0]
            meta_map[base] = (meta["start_time_ms"], meta["end_time_ms"])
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