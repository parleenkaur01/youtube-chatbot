from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter

def get_transcript(video_id):
    try:
        api = YouTubeTranscriptApi()
        transcript_list = api.fetch(video_id, languages=["en"])
        
        transcript = " ".join(t.text.strip() for t in transcript_list)
        return transcript

    except Exception as e:
        print(f"Error fetching transcript: {e}")
        return None

def split_text(text):
    if not text:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return splitter.split_text(text)


def get_chunks(video_id):
    text = get_transcript(video_id)
    return split_text(text) if text else []