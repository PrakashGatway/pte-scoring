"""Read Aloud and Repeat Sentence use the same audio assessor."""
import base64
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from pte.audio import AudioProcessor, AudioQuestion, repeat_sentence_order_marks, score_sgd_chunks
from pte.api import app
from pte.engine import repeat_sentence_content_points


def test_repeat_sentence_order_marks_clear_inversion_only():
    assert repeat_sentence_order_marks('find jobs around here', 'find jobs here around') == [2, 3]
    assert repeat_sentence_order_marks('find jobs around here', 'find jobs around here') == []
    assert repeat_sentence_order_marks('the cat and the dog', 'the cat and the dog') == []


def test_repeat_sentence_content_reports_published_bands():
    assert repeat_sentence_content_points('one two three four', 'one two three four') == (3, 4)
    assert repeat_sentence_content_points('one two three four', 'one two three') == (2, 3)
    assert repeat_sentence_content_points('one two three four', 'one two') == (2, 2)
    assert repeat_sentence_content_points('one two three four', 'one') == (1, 1)
    assert repeat_sentence_content_points('one two three four', 'five six') == (0, 0)
    assert repeat_sentence_content_points('one two three four', 'one three two four') == (2, 3)
    assert repeat_sentence_content_points('one two', 'um one two thanks') == (3, 2)


def test_repeat_sentence_fractional_content_and_official_band():
    from pte.engine import score_question
    from pte.models import Question
    result=score_question(Question(id='rs',type='RS',reference='one two three four',response='one two three'))
    assert result['traits']['content']=={'score':2.25,'max':3}
    assert result['details']['published_rubric_band']==2
    assert result['details']['ordered_match_count']==3


def test_repeat_sentence_text_route_requires_audio():
    result=TestClient(app).post('/v1/score-question',json={
        'id':'rs','type':'RS','reference':'Hello world','response':'Hello world',
    })
    assert result.status_code==422
    assert '/v1/score-audio' in result.json()['detail']


def test_describe_image_uses_pronunciada_with_recognized_transcript(monkeypatch):
    from pathlib import Path
    from pte.api import assessor

    seen={}

    class Assessment:
        scores={'accuracy':.8,'fluency':.6}
        fluency=.6
        audio={}
        words=[SimpleNamespace(text='Sales',prob=.8,start=.1,end=.4)]

    class Scorer:
        def __init__(self,*args,**kwargs):
            pass

        def score(self,audio,reference):
            seen['reference']=reference
            return Assessment()

    monkeypatch.setitem(sys.modules,'pronunciada',SimpleNamespace(Scorer=Scorer))
    monkeypatch.setattr(assessor,'assess',lambda question,traits:{'traits':{'content':4},'feedback':['The trend is described.']})
    sample=Path(__file__).resolve().parents[1]/'examples'/'read-aloud.wav'
    result=TestClient(app).post('/v1/score-audio',json={'question':{'id':'di','type':'DI',
        'prompt':'An image of rising sales.'},'audio_base64':base64.b64encode(sample.read_bytes()).decode()})
    assert result.status_code==200
    data=result.json()
    assert data['status']=='scored'
    assert data['method']=='local_ai_content_with_pronunciada_audio_practice_scoring'
    assert data['traits']['content']['score']==4
    assert data['traits']['pronunciation']['score']==4
    assert data['traits']['oral_fluency']['score']==3
    assert data['details']['speech_source']=='pronunciada_transcript_guided'
    assert data['audio']['proxy_scores_used'] is False
    assert data['audio']['speech_words'][0]['word']=='Sales'
    assert data['audio']['speech_words'][0]['rating']=='good'
    assert data['audio']['delivery_diagnostics']['assessed_word_count']==1
    assert seen['reference']==data['audio']['transcript']


def test_retell_lecture_uses_ai_content_and_pronunciada_delivery(monkeypatch):
    from pathlib import Path
    from pte.api import assessor

    seen={}

    class Assessment:
        scores={'accuracy':.8,'fluency':.6}
        fluency=.6
        audio={}
        words=[SimpleNamespace(text='Trees',prob=.8,start=.1,end=.4)]

    class Scorer:
        def __init__(self,*args,**kwargs):
            pass

        def score(self,audio,reference):
            seen['speech_reference']=reference
            return Assessment()

    def assess(question,traits):
        seen['lecture']=question.reference
        seen['response']=question.response
        return {'traits':{'content':4,'relevance':2},'feedback':['The retelling covers the main idea but misses a supporting detail.']}

    monkeypatch.setitem(sys.modules,'pronunciada',SimpleNamespace(Scorer=Scorer))
    monkeypatch.setattr('pte.api.audio_processor',AudioProcessor())
    monkeypatch.setattr(assessor,'assess',assess)
    sample=Path(__file__).resolve().parents[1]/'examples'/'read-aloud.wav'
    lecture='Trees cool cities and reduce air pollution.'
    result=TestClient(app).post('/v1/score-audio',json={'question':{'id':'rl','type':'RL',
        'reference':lecture},'audio_base64':base64.b64encode(sample.read_bytes()).decode()})
    assert result.status_code==200
    data=result.json()
    assert data['status']=='scored'
    assert data['method']=='local_ai_content_with_pronunciada_audio_practice_scoring'
    assert data['traits']['content']['score']==5.5
    assert data['details']['lecture_relevance']=={'score':2,'max':2}
    assert data['traits']['pronunciation']['score']==4
    assert data['traits']['oral_fluency']['score']==3
    assert data['details']['content_source']=='lecture_transcript'
    assert data['audio']['speech_words'][0]['rating']=='good'
    assert seen['lecture']==lecture
    assert seen['response']==data['audio']['transcript']==seen['speech_reference']


def test_group_discussion_uses_ai_content_and_pronunciada_delivery(monkeypatch):
    from pathlib import Path
    from pte.api import assessor

    seen={}

    class Assessment:
        scores={'accuracy':.8,'fluency':.6}
        fluency=.6
        audio={}
        words=[SimpleNamespace(text='Students',prob=.8,start=.1,end=.4)]

    class Scorer:
        def __init__(self,*args,**kwargs):
            pass

        def score(self,audio,reference):
            seen['speech_reference']=reference
            return Assessment()

    def assess(question,traits):
        seen['discussion']=question.reference
        seen['response']=question.response
        return {'traits':{'content':4},'feedback':['The summary covers two speakers.']}

    monkeypatch.setitem(sys.modules,'pronunciada',SimpleNamespace(Scorer=Scorer))
    monkeypatch.setattr('pte.api.audio_processor',AudioProcessor())
    monkeypatch.setattr(assessor,'assess',assess)
    sample=Path(__file__).resolve().parents[1]/'examples'/'read-aloud.wav'
    discussion='Speaker 1 prefers handwritten notes. Speaker 2 prefers mind maps.'
    result=TestClient(app).post('/v1/score-audio',json={'question':{'id':'sgd','type':'SGD',
        'reference':discussion},'audio_base64':base64.b64encode(sample.read_bytes()).decode()})
    assert result.status_code==200
    data=result.json()
    assert data['status']=='scored'
    assert data['method']=='local_ai_content_with_pronunciada_audio_practice_scoring'
    assert data['traits']['content']['score']==4.4
    assert data['details']['content_before_ease']==4
    assert data['traits']['pronunciation']['score']==4
    assert data['traits']['oral_fluency']['score']==3
    assert data['details']['content_source']=='discussion_transcript'
    assert data['audio']['speech_words'][0]['rating']=='good'
    assert seen['discussion']==discussion
    assert seen['response']==data['audio']['transcript']==seen['speech_reference']


def test_group_discussion_pronunciada_scores_bounded_audio_chunks():
    import numpy as np

    class Scorer:
        durations=[]

        def score(self,audio,reference):
            self.durations.append(len(audio[0])/16000)
            word=SimpleNamespace(text=reference.split()[0],prob=.8,start=.1,end=.4)
            return SimpleNamespace(scores={'accuracy':.8,'fluency':.6},fluency=.6,
                audio={},words=[word])

    asr_words=[SimpleNamespace(word=f'word{i}',start=i*2.0,end=i*2.0+.3)
               for i in range(15)]
    scorer=Scorer()
    result=score_sgd_chunks(scorer,np.zeros(30*16000,dtype=np.float32),asr_words)
    assert len(scorer.durations)>1
    assert max(scorer.durations)<=12.5
    assert result.scores['accuracy']==pytest.approx(.8)
    assert result.scores['fluency']==pytest.approx(.6)
    assert result.words[-1].start>result.words[0].start


def test_respond_to_situation_uses_ai_content_and_pronunciada_delivery(monkeypatch):
    from pathlib import Path
    from pte.api import assessor

    class Assessment:
        scores={'accuracy':.8,'fluency':.6}
        fluency=.6
        audio={}
        words=[SimpleNamespace(text='Manager',prob=.8,start=.1,end=.4)]

    class Scorer:
        def __init__(self,*args,**kwargs): pass
        def score(self,audio,reference): return Assessment()

    seen={}
    def assess(question,traits):
        seen['prompt']=question.prompt
        seen['response']=question.response
        return {'traits':{'content':4},'feedback':['The request is relevant.']}

    monkeypatch.setitem(sys.modules,'pronunciada',SimpleNamespace(Scorer=Scorer))
    monkeypatch.setattr('pte.api.audio_processor',AudioProcessor())
    monkeypatch.setattr(assessor,'assess',assess)
    sample=Path(__file__).resolve().parents[1]/'examples'/'read-aloud.wav'
    prompt='Tell the spa manager which advertised services were unavailable and ask for help.'
    result=TestClient(app).post('/v1/score-audio',json={'question':{'id':'rts','type':'RTS',
        'prompt':prompt},'audio_base64':base64.b64encode(sample.read_bytes()).decode()})
    assert result.status_code==200
    data=result.json()
    assert data['status']=='scored'
    assert data['method']=='local_ai_content_with_pronunciada_audio_practice_scoring'
    assert data['traits']['content']['score']==4
    assert 'content_ease_multiplier' not in data['details']
    assert data['traits']['pronunciation']['score']==4
    assert data['traits']['oral_fluency']['score']==3
    assert data['details']['content_source']=='situation_prompt'
    assert data['audio']['speech_words'][0]['rating']=='good'
    assert seen['prompt']==prompt
    assert seen['response']==data['audio']['transcript']


def test_repeat_sentence_retry_uses_explicit_asr_fallback(monkeypatch):
    from pathlib import Path

    class RetryAssessment:
        scores={'accuracy': .48, 'fluency': .7}
        fluency=.7
        audio={'retry_recommended': True, 'issues': ['too_short', 'mostly_silence']}
        words=[]

        def to_dict(self):
            return {'words': []}

        def coaching(self, max_items):
            return []

    class Scorer:
        def __init__(self, *args, **kwargs):
            pass

        def score(self, *args):
            return RetryAssessment()

    class WhisperModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, *args, **kwargs):
            segment=SimpleNamespace(text='Publication of the new book',words=[
                SimpleNamespace(word=word,start=i*.25,end=i*.25+.2,probability=.9)
                for i,word in enumerate('Publication of the new book'.split())])
            return [segment],None

    monkeypatch.setitem(sys.modules, 'pronunciada', SimpleNamespace(Scorer=Scorer))
    monkeypatch.setattr('faster_whisper.WhisperModel', WhisperModel)
    sample=Path(__file__).resolve().parents[1] / 'examples' / 'read-aloud.wav'
    body=AudioQuestion.model_validate({'question':{'id':'rs','type':'RS',
        'reference':'She was in England for the publication of her new book.'},
        'audio_base64':base64.b64encode(sample.read_bytes()).decode()})
    result=AudioProcessor().process(body)
    assert result['status']=='pending'
    assert result['method']=='recording_quality_retry'
    assert result['pending_traits']==['content','pronunciation','oral_fluency']
    assert 'content' not in result['traits']
    assert result['details']['partial_asr_content_estimate']==1.09
    assert 'too_short' in result['details']['audio_retry_reason']
    assert 'Record the full answer' in result['feedback'][-1]


@pytest.mark.parametrize('question_type,content_max,short_audio', [('RA', 5, False), ('RS', 3, False), ('RS', 3, True)])
def test_speaking_reference_tasks_use_pronunciada(monkeypatch, question_type, content_max, short_audio):
    words = [
        SimpleNamespace(text='Hello', omitted=False, prob=.9, start=.1, end=.4),
        SimpleNamespace(text='world', omitted=False, prob=.8, start=.5, end=.8),
    ]

    class Assessment:
        scores = {'accuracy': .8, 'fluency': .6}
        fluency = .6
        audio = {}

        def __init__(self):
            self.words = words
            self.audio = {'retry_recommended': True, 'speech_s': 1.1,
                          'issues': ['too_short']} if short_audio else {}

        def to_dict(self):
            return {'words': [
                {'text': word.text, 'omitted': word.omitted, 'prob': word.prob,
                 'start': word.start, 'end': word.end}
                for word in self.words
            ]}

        def coaching(self, max_items):
            return []

        def sound_feedback(self):
            return []

    class Scorer:
        def __init__(self, language, precision):
            assert (language, precision) == ('en', 'fp32')

        def score(self, audio, reference):
            assert reference == 'Hello world'
            return Assessment()

    monkeypatch.setitem(sys.modules, 'pronunciada', SimpleNamespace(Scorer=Scorer))
    if question_type == 'RS':
        class WhisperModel:
            def __init__(self, *args, **kwargs):
                pass

            def transcribe(self, *args, **kwargs):
                segment=SimpleNamespace(text='Hello',words=[
                    SimpleNamespace(word='Hello',start=.1,end=.4,probability=.9),
                ])
                return [segment], None

        monkeypatch.setattr('faster_whisper.WhisperModel', WhisperModel)
    from pathlib import Path
    sample = Path(__file__).resolve().parents[1] / 'examples' / 'read-aloud.wav'
    body = AudioQuestion.model_validate({
        'question': {'id': 'q', 'type': question_type, 'reference': 'Hello world'},
        'audio_base64': base64.b64encode(sample.read_bytes()).decode(),
    })
    result = AudioProcessor().process(body)
    assert result['method'] == 'pronunciada_audio_practice_scoring'
    assert result['details']['speech_source'] == 'pronunciada'
    assert result['traits']['content']['max'] == content_max
    assert result['traits']['pronunciation']['score'] == 4
    assert result['traits']['oral_fluency']['score'] == 3
    if short_audio:
        assert any('short part of your recording' in message for message in result['feedback'])
    if question_type == 'RS':
        assert result['audio']['order_source'] == 'faster_whisper_independent_transcript'
        assert all(not word['wrong_order'] for word in result['audio']['reference_words'])
        assert result['traits']['content']['score'] == 3
        assert result['details']['content_source'] == 'pronunciada_word_presence'
        assert result['audio']['reference_words'][1]['content_missed'] is False
