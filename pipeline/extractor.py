import re
from youtube_transcript_api import YouTubeTranscriptApi


def extract_video_id(url: str) -> str:
    pattern = r"(?:v=|\/)([0-9A-Za-z_-]{11}).*"
    match = re.search(pattern, url)
    if not match:
        raise ValueError("Please enter a valid YouTube video URL.")
    return match.group(1)


def fetch_transcript(url: str) -> str:
    video_id = extract_video_id(url)
    api = YouTubeTranscriptApi()
    fetched = api.fetch(video_id, languages=["en"])
    text = " ".join(snippet.text.strip() for snippet in fetched if snippet.text.strip())
    if not text:
        raise ValueError("No English transcript was found for this video.")
    return text
