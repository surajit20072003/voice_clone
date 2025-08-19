
import os
import uuid
import ollama
import subprocess
import re
import json
import random
import math
import logging
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.parsers import MultiPartParser, FormParser
from rest_framework import status
from django.http import FileResponse
from django.shortcuts import render
from gtts import gTTS  # <-- NEW: Import gTTS

# Get a logger instance specific to this module
logger = logging.getLogger(__name__)

# --- Global Initializations ---
try:
    from TTS.api import TTS
    # Set gpu=True if you have a GPU
    tts_model = TTS(model_name="tts_models/multilingual/multi-dataset/your_tts", progress_bar=False, gpu=False) 
    logger.info("TTS model loaded successfully as a global variable.")
except ImportError:
    logger.warning("Coqui TTS library not found. TTS functionality will be disabled.")
    tts_model = None
except Exception as e:
    logger.error(f"Failed to load TTS model globally: {e}", exc_info=True)
    tts_model = None

try:
    import inflect
    p = inflect.engine()
    logger.info("Inflect engine loaded successfully.")
except ImportError:
    logger.warning("Inflect library not found. Number-to-words conversion will be skipped.")
    p = None

try:
    import ollama
    # Check if Ollama is running and LLaMA3 is available
    response = ollama.chat(model='llama3', messages=[{'role': 'user', 'content': 'Test LLaMA3'}])
    logger.info("LLaMA3 and Ollama connection successful.")
except ImportError:
    logger.warning("Ollama library not found. LLaMA3 functionality will be disabled.")
    ollama = None
except Exception as e:
    logger.error(f"Failed to connect to LLaMA3: {e}", exc_info=True)
    ollama = None
# --- End Global Initializations ---

#
# The run_wav2lip_full and other utility functions remain unchanged as they are shared logic.
#

class GenerateLipSync(APIView):
    parser_classes = (MultiPartParser, FormParser)

    def run_wav2lip_full(self, input_video_path, audio_path, output_path, checkpoint_path, inference_dir):
        logger.info(f"Running Wav2Lip: face='{input_video_path}', audio='{audio_path}', output='{output_path}'")
        abs_checkpoint_path = os.path.abspath(checkpoint_path)
        abs_input_video_path = os.path.abspath(input_video_path)
        abs_audio_path = os.path.abspath(audio_path)
        abs_output_path = os.path.abspath(output_path)
        abs_inference_dir = os.path.abspath(inference_dir)

        if not os.path.exists(abs_checkpoint_path):
            raise FileNotFoundError(f"Wav2Lip checkpoint not found: {abs_checkpoint_path}")
        if not os.path.exists(abs_input_video_path):
            raise FileNotFoundError(f"Input face video not found: {abs_input_video_path}")
        if not os.path.exists(abs_audio_path):
            raise FileNotFoundError(f"Audio file not found: {abs_audio_path}")
        if not os.path.isdir(abs_inference_dir):
            raise FileNotFoundError(f"Wav2Lip inference directory not found: {abs_inference_dir}")

        try:
            result = subprocess.run([
                "python3", "inference.py",
                "--checkpoint_path", abs_checkpoint_path,
                "--face", abs_input_video_path,
                "--audio", abs_audio_path,
                "--outfile", abs_output_path,
                "--resize_factor", "2",
                "--pads", "0", "10", "0", "0"
            ], cwd=abs_inference_dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)

            logger.info(f"Wav2Lip stdout: {result.stdout}")
            logger.info(f"Wav2Lip stderr: {result.stderr}")

        except subprocess.CalledProcessError as e:
            error_message = (
                f"Wav2Lip subprocess failed with exit code {e.returncode}.\n"
                f"Command: {' '.join(e.cmd)}\n"
                f"Stdout: {e.stdout}\n"
                f"Stderr: {e.stderr}"
            )
            logger.error(error_message, exc_info=True)
            raise Exception(error_message)
        except Exception as e:
            logger.error(f"Error running Wav2Lip subprocess: {e}", exc_info=True)
            raise

    def post(self, request):
        input_video_path = None
        input_audio_path = None
        tts_audio_path = None
        slowed_audio_path = None
        slowed_video_path = None
        final_output_video_path = None
        temp_concat_list_path = None
        temp_concat_clip_path = None
        final_video_input_path = None

        try:
            video_file = request.FILES.get('video')
            input_text = request.data.get('text')
            speaker_id = request.data.get('speaker_id') or "default"
            lang = request.data.get('lang')

            if not video_file or not input_text or not lang:
                return Response({'error': 'Video, text, and language are required.'}, status=status.HTTP_400_BAD_REQUEST)

            base_dir = 'media/temp'
            speaker_dir = f'media/speakers/{speaker_id}'
            os.makedirs(base_dir, exist_ok=True)
            os.makedirs(speaker_dir, exist_ok=True)

            uid = str(uuid.uuid4())
            input_video_path = os.path.join(base_dir, f"{uid}_input.mp4")
            input_audio_path = os.path.join(base_dir, f"{uid}_orig.wav")
            tts_audio_path = os.path.join(base_dir, f"{uid}_tts.mp3") # Changed to .mp3 as gTTS defaults to it
            final_output_video_path = os.path.join(base_dir, f"{uid}_result.mp4")
            temp_concat_list_path = os.path.join(base_dir, f"{uid}_clip_list.txt")
            temp_concat_clip_path = os.path.join(base_dir, f"{uid}_concat.mp4")
            final_video_input_path = os.path.join(base_dir, f"{uid}_video_input.mp4")

            with open(input_video_path, 'wb') as f:
                for chunk in video_file.chunks():
                    f.write(chunk)

            subprocess.run(["ffmpeg", "-y", "-i", input_video_path, "-q:a", "0", "-map", "a", input_audio_path], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            stored_audio_path = os.path.join(speaker_dir, "voice_reference.wav")
            subprocess.run(["cp", input_audio_path, stored_audio_path], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

            video_duration_output = subprocess.check_output([
                "ffprobe", "-i", input_video_path, "-show_entries", "format=duration", "-v", "quiet", "-of", "csv=p=0"
            ], text=True).strip()
            video_duration = float(video_duration_output)

            clip_paths = []
            clip_duration_secs = 5
            for i in range(int(video_duration // clip_duration_secs)):
                start_time = i * clip_duration_secs
                clip_path = os.path.join(speaker_dir, f"clip_{i}.mp4")
                subprocess.run([
                    "ffmpeg", "-y", "-ss", str(start_time), "-i", input_video_path,
                    "-t", str(clip_duration_secs), "-c", "copy", "-an", clip_path
                ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if os.path.exists(clip_path):
                    clip_paths.append(clip_path)

            if not clip_paths:
                return Response({'error': 'Video was too short to create clips.'}, status=status.HTTP_400_BAD_REQUEST)
            
            clips_file_path = os.path.join(speaker_dir, "clips.json")
            with open(clips_file_path, 'w') as f:
                json.dump(clip_paths, f)
            
            # --- START: Updated TTS Logic ---
            if lang == 'en':
                if tts_model is None:
                     return Response({'error': 'TTS model not loaded.'}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

                tts_model.tts_to_file(text=input_text, speaker_wav=input_audio_path, file_path=tts_audio_path, language="en")
            
            elif lang == 'hi':
                # NEW LOGIC: Use gTTS for Hindi
                logger.info("Generating Hindi audio with gTTS...")
                tts = gTTS(text=input_text, lang='hi')
                tts.save(tts_audio_path)
                logger.info(f"Hindi audio saved to: {tts_audio_path}")

            # --- END: Updated TTS Logic ---

            # --- START: CORRECTED LOGIC TO SLOW VIDEO AND AUDIO ---
            slowed_audio_path = os.path.join(base_dir, f"{uid}_tts_slow.wav")
            slow_factor_audio = 0.90 # Slow down audio to 90% speed
            subprocess.run(["ffmpeg", "-y", "-i", tts_audio_path, "-filter:a", f"atempo={slow_factor_audio}", slowed_audio_path], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            
            audio_duration_output = subprocess.check_output([
                "ffprobe", "-i", slowed_audio_path, "-show_entries", "format=duration", "-v", "quiet", "-of", "csv=p=0"
            ], text=True).strip()
            audio_duration = float(audio_duration_output)

            clip_duration_secs = 5
            num_clips_needed = math.ceil(audio_duration / clip_duration_secs)
            selected_clips = (clip_paths * num_clips_needed)[:num_clips_needed]
            
            with open(temp_concat_list_path, 'w') as f:
                for clip in selected_clips:
                    f.write(f"file '{os.path.abspath(clip)}'\n")

            subprocess.run([
                "ffmpeg", "-y", "-f", "concat", "-safe", "0",
                "-i", temp_concat_list_path, "-c", "copy", "-an",
                temp_concat_clip_path
            ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            
            slowed_video_path = os.path.join(base_dir, f"{uid}_slowed_video.mp4")
            slow_factor_video = 1 / slow_factor_audio # Inverse of audio slow factor
            subprocess.run([
                "ffmpeg", "-y", "-i", temp_concat_clip_path,
                "-filter:v", f"setpts={slow_factor_video}*PTS",
                "-t", str(audio_duration), "-c:v", "libx264", "-an",
                slowed_video_path
            ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

            # Merge slowed video with slowed audio
            subprocess.run([
                "ffmpeg", "-y", "-i", slowed_video_path,
                "-i", slowed_audio_path,
                "-c:v", "libx264", "-c:a", "aac", "-map", "0:v:0", "-map", "1:a:0",
                final_video_input_path
            ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            # --- END: CORRECTED LOGIC ---
            
            self.run_wav2lip_full(
                input_video_path=final_video_input_path,
                audio_path=slowed_audio_path, # Pass the slowed audio to Wav2Lip
                output_path=final_output_video_path,
                checkpoint_path="../Wav2Lip/checkpoints/wav2lip_gan.pth",
                inference_dir="../Wav2Lip"
            )
            
            if not os.path.exists(final_output_video_path):
                raise Exception(f"Wav2Lip did not produce the expected output file: {final_output_video_path}")

            return FileResponse(open(final_output_video_path, 'rb'), content_type='video/mp4')

        except Exception as e:
            logger.error(f"An unexpected error occurred: {e}", exc_info=True)
            return Response({'error': f"Internal server error: {str(e)}"}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
        finally:
            paths_to_clean = [
                input_video_path, input_audio_path, tts_audio_path, slowed_audio_path, slowed_video_path,
                final_output_video_path, temp_concat_list_path, temp_concat_clip_path, final_video_input_path
            ]
            for path in paths_to_clean:
                if path and os.path.exists(path):
                    try:
                        os.remove(path)
                    except Exception as e:
                        logger.error(f"Error cleaning up temporary file '{path}': {e}", exc_info=True)


class GenerateFromBrowserTextToVideo(APIView):
    

    def run_wav2lip_full(self, input_video_path, audio_path, output_path, checkpoint_path, inference_dir):
        logger.info(f"Running Wav2Lip: face='{input_video_path}', audio='{audio_path}', output='{output_path}'")
        abs_checkpoint_path = os.path.abspath(checkpoint_path)
        abs_input_video_path = os.path.abspath(input_video_path)
        abs_audio_path = os.path.abspath(audio_path)
        abs_output_path = os.path.abspath(output_path)
        abs_inference_dir = os.path.abspath(inference_dir)

        if not os.path.exists(abs_checkpoint_path):
            raise FileNotFoundError(f"Wav2Lip checkpoint not found: {abs_checkpoint_path}")
        if not os.path.exists(abs_input_video_path):
            raise FileNotFoundError(f"Input face image not found: {abs_input_video_path}")
        if not os.path.exists(abs_audio_path):
            raise FileNotFoundError(f"Audio file not found: {abs_audio_path}")
        if not os.path.isdir(abs_inference_dir):
            raise FileNotFoundError(f"Wav2Lip inference directory not found: {abs_inference_dir}")

        try:
            result = subprocess.run([
                "python3", "inference.py",
                "--checkpoint_path", abs_checkpoint_path,
                "--face", abs_input_video_path,
                "--audio", abs_audio_path,
                "--outfile", abs_output_path,
                "--resize_factor", "2",
                "--pads", "0", "10", "0", "0"
            ], cwd=abs_inference_dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)

            logger.info(f"Wav2Lip stdout: {result.stdout}")
            logger.info(f"Wav2Lip stderr: {result.stderr}")
        except subprocess.CalledProcessError as e:
            error_message = (
                f"Wav2Lip subprocess failed with exit code {e.returncode}.\n"
                f"Command: {' '.join(e.cmd)}\n"
                f"Stdout: {e.stdout}\n"
                f"Stderr: {e.stderr}"
            )
            logger.error(error_message, exc_info=True)
            raise Exception(error_message)
        except Exception as e:
            logger.error(f"Error running Wav2Lip subprocess: {e}", exc_info=True)
            raise

    def generate_llama_response(self, prompt):
        if ollama is None:
            raise Exception("LLaMA3 functionality is disabled because Ollama is not available.")
        try:
            response = ollama.chat(model='llama3', messages=[
                {'role': 'user', 'content': prompt}
            ])
            llama_answer = response['message']['content']
            return llama_answer
        except Exception as e:
            logger.error(f"LLaMA 3 generation failed: {e}", exc_info=True)
            raise Exception(f"LLaMA 3 generation failed. Is Ollama running and is 'llama3' model pulled? Error: {str(e)}")

    def convert_numbers_to_words(self, text):
        global p
        if p is None:
            return text
        try:
            return re.sub(r'\d+', lambda match: p.number_to_words(match.group()), text)
        except Exception as e:
            logger.warning(f"Inflect conversion failed: {e}. Using original text.", exc_info=True)
            return text

    def post(self, request):
        tts_audio_path = None
        slowed_audio_path = None
        slowed_video_path = None
        final_output_video_path = None
        temp_concat_list_path = None
        temp_concat_clip_path = None
        final_video_input_path = None
        
        try:
            input_text = request.data.get('text')
            speaker_id = request.data.get('speaker_id')
            lang = request.data.get('lang')

            if not input_text or not speaker_id or not lang:
                return Response({'error': 'Text, speaker_id, and language are required.'}, status=status.HTTP_400_BAD_REQUEST)

            speaker_dir = f'media/speakers/{speaker_id}'
            stored_audio_path = os.path.join(speaker_dir, "voice_reference.wav")
            clips_file_path = os.path.join(speaker_dir, "clips.json")

            if not os.path.exists(stored_audio_path) or not os.path.exists(clips_file_path):
                return Response({'error': f'Speaker profile not found for ID: {speaker_id}. Please register a speaker using the /generate_lipsync/ endpoint first.'}, status=status.HTTP_404_NOT_FOUND)

            with open(clips_file_path, 'r') as f:
                clip_paths = json.load(f)
            
            if not clip_paths:
                return Response({'error': f'No video clips found for speaker ID: {speaker_id}.'}, status=status.HTTP_404_NOT_FOUND)

            conversational_prompt = (
                f"As a helpful and friendly AI assistant, respond naturally and conversationally "
                f"to the following query. Keep your answer concise, ideally within 1-2 sentences, "
                f"and make it sound like a real person talking: \n{input_text}"
            )
            generated_answer = self.generate_llama_response(conversational_prompt)
            cleaned_text = self.convert_numbers_to_words(generated_answer)
            
            base_dir = 'media/temp'
            os.makedirs(base_dir, exist_ok=True)
            uid = str(uuid.uuid4())
            tts_audio_path = os.path.join(base_dir, f"{uid}_tts.mp3") # Changed to .mp3 as gTTS defaults to it
            final_output_video_path = os.path.join(base_dir, f"{uid}_result.mp4")
            temp_concat_list_path = os.path.join(base_dir, f"{uid}_clip_list.txt")
            temp_concat_clip_path = os.path.join(base_dir, f"{uid}_concat.mp4")
            final_video_input_path = os.path.join(base_dir, f"{uid}_video_input.mp4")

            # --- START: Updated TTS Logic ---
            if lang == 'en':
                global tts_model
                if tts_model is None:
                    return Response({'error': 'TTS model not loaded or initialized.'}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

                tts_model.tts_to_file(
                    text=cleaned_text,
                    speaker_wav=stored_audio_path,
                    file_path=tts_audio_path,
                    language="en"
                )

            elif lang == 'hi':
                # NEW LOGIC: Use gTTS for Hindi
                logger.info("Generating Hindi audio with gTTS...")
                tts = gTTS(text=cleaned_text, lang='hi')
                tts.save(tts_audio_path)
                logger.info(f"Hindi audio saved to: {tts_audio_path}")
            # --- END: Updated TTS Logic ---

            # --- START: CORRECTED LOGIC TO SLOW VIDEO AND AUDIO ---
            slowed_audio_path = os.path.join(base_dir, f"{uid}_tts_slow.wav")
            slow_factor_audio = 0.90
            subprocess.run(["ffmpeg", "-y", "-i", tts_audio_path, "-filter:a", f"atempo={slow_factor_audio}", slowed_audio_path], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            
            audio_duration_output = subprocess.check_output([
                "ffprobe", "-i", slowed_audio_path, "-show_entries", "format=duration", "-v", "quiet", "-of", "csv=p=0"
            ], text=True).strip()
            audio_duration = float(audio_duration_output)

            clip_duration_secs = 5
            num_clips_needed = math.ceil(audio_duration / clip_duration_secs)
            selected_clips = (clip_paths * num_clips_needed)[:num_clips_needed]
            
            with open(temp_concat_list_path, 'w') as f:
                for clip in selected_clips:
                    f.write(f"file '{os.path.abspath(clip)}'\n")

            subprocess.run([
                "ffmpeg", "-y", "-f", "concat", "-safe", "0",
                "-i", temp_concat_list_path, "-c", "copy", "-an",
                temp_concat_clip_path
            ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            
            slowed_video_path = os.path.join(base_dir, f"{uid}_slowed_video.mp4")
            slow_factor_video = 1 / slow_factor_audio
            subprocess.run([
                "ffmpeg", "-y", "-i", temp_concat_clip_path,
                "-filter:v", f"setpts={slow_factor_video}*PTS",
                "-t", str(audio_duration), "-c:v", "libx264", "-an",
                slowed_video_path
            ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

            # Merge slowed video with slowed audio
            subprocess.run([
                "ffmpeg", "-y", "-i", slowed_video_path,
                "-i", slowed_audio_path,
                "-c:v", "libx264", "-c:a", "aac", "-map", "0:v:0", "-map", "1:a:0",
                final_video_input_path
            ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            # --- END: CORRECTED LOGIC ---

            self.run_wav2lip_full(
                input_video_path=final_video_input_path,
                audio_path=slowed_audio_path,
                output_path=final_output_video_path,
                checkpoint_path="../Wav2Lip/checkpoints/wav2lip_gan.pth",
                inference_dir="../Wav2Lip"
            )

            if not os.path.exists(final_output_video_path):
                raise Exception(f"Wav2Lip did not produce the expected output file: {final_output_video_path}")

            return FileResponse(open(final_output_video_path, 'rb'), content_type='video/mp4')

        except Exception as e:
            logger.error(f"An unexpected error occurred: {e}", exc_info=True)
            return Response({'error': f"Internal server error: {str(e)}"}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
        finally:
            paths_to_clean = [
                tts_audio_path, slowed_audio_path, slowed_video_path, final_output_video_path,
                temp_concat_list_path, temp_concat_clip_path, final_video_input_path
            ]
            for path in paths_to_clean:
                if path and os.path.exists(path):
                    try:
                        os.remove(path)
                    except Exception as e:
                        logger.error(f"Error cleaning up temporary file '{path}': {e}", exc_info=True)
                        
                        
class GenerateOnlyTextAnswer(APIView):
    parser_classes = (FormParser,)

    def generate_llama_response(self, prompt):
        logger.info(f"Sending prompt to LLaMA3 for text answer: '{prompt}'")
        if ollama is None:
            raise Exception("LLaMA3 functionality is disabled because Ollama is not available.")
        try:
            response = ollama.chat(model='llama3', messages=[
                {'role': 'user', 'content': prompt}
            ])
            llama_answer = response['message']['content']
            logger.info(f"LLaMA3 text answer received: '{llama_answer}'")
            return llama_answer
        except Exception as e:
            logger.error(f"LLaMA 3 generation failed for text answer: {e}", exc_info=True)
            raise Exception(f"LLaMA 3 generation failed. Is Ollama running and is 'llama3' model pulled? Error: {str(e)}")

    def post(self, request):
        user_input = request.data.get('text')

        if not user_input:
            logger.warning("Missing text input for GenerateOnlyTextAnswer.")
            return Response({'error': 'Text input is required.'}, status=status.HTTP_400_BAD_REQUEST)
        
        try:
            # Add summarization style prompt
            summarization_prompt = f"simple in 1-2 line English sentences, only answer,always check and clarify the answer: \n{user_input}"
            generated_answer = self.generate_llama_response(summarization_prompt)
            return Response({'answer': generated_answer}, status=status.HTTP_200_OK)
        except Exception as e:
            logger.error(f"An unexpected error occurred in GenerateOnlyTextAnswer: {e}", exc_info=True)
            return Response({'error': f"Internal server error: {str(e)}"}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)