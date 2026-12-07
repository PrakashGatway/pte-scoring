"""Keep learner feedback focused on the answer and the next practice step."""
import re


_technical=re.compile(r'\b(?:pronunciada|faster.whisper|whisper|asr|llm|language\s*tool|'
                      r'language_tool|local ai|ai assessment|ai writing review|scoring model|'
                      r'transcription engine|proxy scores?|uncalibrated|calibrat(?:ed|ion)|'
                      r'published rubric|pearson content rubric|scoring system)\b',re.I)


def learner_feedback(messages, question_type):
    result=[]
    for message in messages:
        if not isinstance(message,str) or not message.strip():
            continue
        note=message.strip()
        lower=note.casefold()
        if lower.startswith(('llm unavailable','ai writing review unavailable','writing assessment unavailable')):
            note='Your answer could not be fully reviewed right now. Please try again.'
        elif lower.startswith('audio pronunciation and fluency evidence required'):
            note='Record your answer to receive pronunciation and fluency feedback.'
        elif lower.startswith(('pronunciada detected short','pronunciada scored a short','pronunciada recommends retrying')):
            note='Only a short part of your recording was clear. Speak the full answer and try again.'
        elif lower.startswith(('pronunciada could not assess','pronunciada could not reliably score')):
            note='Your recording was difficult to hear clearly. Record the full answer with less silence and try again.'
        elif lower.startswith('only a lecture description was supplied'):
            note='For a fuller review, include the lecture’s main ideas and how they relate.'
        elif lower.startswith('only a discussion description was supplied'):
            note='For a fuller review, include each speaker’s main view and how the views relate.'
        elif lower.startswith('delivery:'):
            count=re.search(r'Delivery:\s*(\d+)',note)
            note=(f'You paused {count.group(1)} time(s) for at least 0.7 seconds. '
                  'Practice speaking in smooth phrases.' if count else 'Practice speaking in smooth phrases.')
        elif lower.startswith(('repeat sentence content uses','content uses pronunciada',
                               'audio trait scores and colors are','word stress shows the average',
                               'pronunciation uses pronunciada')) or 'pronunciation uses pronunciada' in lower:
            continue
        elif _technical.search(note):
            continue
        if note not in result:
            result.append(note)
    if not result:
        result.append('Review your answer against the question and practice the parts you found difficult.'
                      if question_type not in {'RA','RS','DI','RL','SGD','RTS'} else
                      'Listen to your recording and practice any unclear words or pauses.')
    return result
