"""Local transcription and transparent, uncalibrated acoustic proxies."""
import base64, io, os, threading
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from .models import Question, SpeechEvidence, SpeechWord
from .config import SPOKEN
from .engine import score_question, tokens
from .feedback import learner_feedback

RA_CONTENT_SHORT_WORDS = frozenset({'the', 'a', 'an', 'be', 'to', 'of', 'in', 'on', 'at', 'as', 'is', 'it', 'and', 'or', 'for'})

def ra_delivery_points(model_score):
    """Map a Pronunciada probability directly to the five-point practice scale."""
    return round(5 * model_score, 2)

def score_sgd_chunks(scorer, waveform, asr_words):
    """Bound Pronunciada's alignment size for long spontaneous responses."""
    chunks=[]; current=[]
    for word in asr_words:
        if current and word.end-current[0].start>12:
            chunks.append(current); current=[]
        current.append(word)
    if current: chunks.append(current)
    scored=[]; aligned=[]
    for chunk in chunks:
        start=max(0,chunk[0].start-0.15)
        end=min(len(waveform)/16000,chunk[-1].end+0.15)
        if end-start<0.25: continue
        text=' '.join(word.word.strip() for word in chunk)
        assessment=scorer.score((waveform[int(start*16000):int(end*16000)],16000),text)
        if not assessment.words: continue
        if assessment.audio and assessment.audio.get('retry_recommended') and (assessment.audio.get('speech_s') or 0)<0.9:
            continue
        scored.append((assessment,len(assessment.words)))
        aligned.extend(SimpleNamespace(text=word.text,prob=word.prob,
            omitted=getattr(word,'omitted',False),start=word.start+start,end=word.end+start)
            for word in assessment.words)
    if not scored: raise RuntimeError('Pronunciada found no assessable discussion speech')
    total=sum(weight for _,weight in scored)
    accuracy=sum(assessment.scores['accuracy']*weight for assessment,weight in scored)/total
    fluency=sum(assessment.scores.get('fluency',assessment.fluency)*weight for assessment,weight in scored)/total
    return SimpleNamespace(scores={'accuracy':accuracy,'fluency':fluency},fluency=fluency,
        audio={'chunk_count':len(scored)},words=aligned)


def repeat_sentence_order_marks(reference, transcript):
    """Flag clear inversions of unique words in an independent ASR transcript."""
    expected=tokens(reference)
    heard=tokens(transcript)
    if not expected or not heard:
        return []
    positions={word:i for i,word in enumerate(expected) if expected.count(word)==1 and heard.count(word)==1}
    observed=[(positions[word],word) for word in heard if word in positions]
    misplaced=set()
    for (first,_),(second,_) in zip(observed,observed[1:]):
        if first>second:
            misplaced.update((first,second))
    return sorted(misplaced)


class AudioQuestion(BaseModel):
    model_config=ConfigDict(extra='forbid')
    question: Question
    audio_base64: str = Field(min_length=0,max_length=14000000)
    allow_proxy_scores: bool = False

def read_aloud_skills(confidence, fluency, pace, wpm, has_speech, enabled):
    """Expose measurable audio diagnostics without presenting ASR confidence as pronunciation."""
    available=has_speech
    reason='No speech detected.'
    def metric(label, value, explanation):
        return {'label':label, 'percent':round(min(100,max(0,value)),1) if available else None,
                'status':'estimated' if available else 'unavailable',
                'explanation':explanation if available else reason}
    return {'score_kind':'uncalibrated_audio_diagnostics',
            'description':'Audio diagnostics are experimental. Recognition confidence is not pronunciation accuracy, and only trusted acoustic evidence can complete spoken trait points.',
            'metrics':{
                'pronunciation_accuracy':{'label':'Pronunciation accuracy','percent':None,'status':'unavailable',
                    'explanation':'No phoneme-level pronunciation assessor is installed. Speech recognition confidence cannot measure pronunciation.'},
                'recognition_confidence':metric('Speech recognition confidence',100*confidence,
                    'How confidently the speech recognizer identified the words; this does not measure pronunciation quality.'),
                'fluency':metric('Fluency estimate',20*fluency,
                    'Timing estimate combining speaking pace and the proportion of pauses lasting at least 0.5 seconds.'),
                'stress':{'label':'Stress','percent':None,'status':'unavailable',
                    'explanation':'The current model does not assess syllable or word stress. A dedicated stress assessor is required.'},
                'speed':{**metric('Speed',100*pace,
                    'Pace fit: 100% at 100–230 words/min, reduced outside that range. This is a practice heuristic, not a Pearson target.'),
                    'words_per_minute':round(wpm,2) if has_speech else None}}}

class AudioProcessor:
    def __init__(self):
        self._model=None; self._lock=threading.Lock()
        self._ra_model=None
        self.model_name=os.getenv('PTE_WHISPER_MODEL','base.en')

    def process(self,body,assessor=None):
        if body.question.type not in SPOKEN|{'ASQ'}: raise ValueError('Audio response only allowed for speaking questions')
        from faster_whisper import WhisperModel
        from faster_whisper.audio import decode_audio
        encoded=body.audio_base64.strip()
        # Browser FileReader clients sometimes send a complete data URL.
        # Accept it as well as raw Base64 so the API is usable from both Node
        # and browser clients.
        if encoded.startswith('data:'):
            try: encoded=encoded.split(',',1)[1]
            except IndexError as e: raise ValueError('Invalid audio data URL') from e
        encoded=''.join(encoded.split())
        try:
            encoded += '=' * (-len(encoded) % 4)
            data=base64.b64decode(encoded,validate=True)
        except Exception as e: raise ValueError('Invalid base64 audio') from e
        if len(data)>10000000: raise ValueError('Audio exceeds 10MB')
        try: waveform=decode_audio(io.BytesIO(data),sampling_rate=16000)
        except Exception as e:
            raise ValueError('Cannot decode audio; send a valid WAV, MP3, or WebM recording') from e
        duration=len(waveform)/16000
        if not 0.01<=duration<=300: raise ValueError('Audio duration must be 0.25–240 seconds')
        # Silence is checked before inference to avoid hallucinated silent transcripts.
        rms=float(np.sqrt(np.mean(waveform**2)))
        transcription_model='pronunciada_reference_alignment' if body.question.type in {'RA','RS'} else self.model_name
        if rms<0.001:
            transcript=''; words=[]
        else:
            with self._lock:
                if body.question.type=='RA':
                    transcript=''; words=[]
                else:
                    if self._model is None:
                        self._model=WhisperModel(self.model_name,device='cpu',compute_type='int8',download_root=str(Path(__file__).resolve().parents[1]/'models'))
                    segments,_=self._model.transcribe(waveform,language='en',word_timestamps=True,vad_filter=True,
                        beam_size=3 if body.question.type in {'SGD','RTS'} else 5,condition_on_previous_text=False)
                    segments=list(segments)
                    transcript=' '.join(s.text.strip() for s in segments)
                    words=[w for s in segments for w in (s.words or [])]
        gaps=[max(0,words[i+1].start-w.end) if i+1<len(words) else 0 for i,w in enumerate(words)]
        confidence=float(np.mean([w.probability for w in words])) if words else 0
        speech_span=max(0.1,words[-1].end-words[0].start) if words else duration
        wpm=len(words)*60/speech_span
        pause_ratio=sum(g for g in gaps if g>=0.5)/speech_span
        # ASR confidence is a recognition proxy, NOT phoneme-level pronunciation.
        pronunciation=round(5*confidence,2)
        pace=min(1,wpm/100,230/max(wpm,1))
        fluency=round(5*pace*max(0,1-pause_ratio),2) if words else 0
        q=body.question.model_copy(update={'response':transcript,'speech':None,'skipped':False})
        ra_report=None
        rs_retry=None
        short_audio_warning=None
        transcript_speech_warning=None
        transcript_word_report=None
        if q.type in {'DI','RL','SGD','RTS'} and transcript.strip() and rms>=0.001:
            try:
                from pronunciada import Scorer
                with self._lock:
                    if self._ra_model is None:
                        self._ra_model=Scorer('en',precision='fp32')
                    if q.type in {'SGD','RTS'} and not words:
                        raise RuntimeError('No timed words available for bounded spontaneous-speech assessment')
                    speech_assessment=(score_sgd_chunks(self._ra_model,waveform,words)
                        if q.type in {'SGD','RTS'} else self._ra_model.score((waveform,16000),transcript))
                speech_accuracy=speech_assessment.scores.get('accuracy')
                speech_delivery=speech_assessment.scores.get('fluency',speech_assessment.fluency)
                if not all(isinstance(value,(int,float)) and np.isfinite(value) and 0<=value<=1 for value in (speech_accuracy,speech_delivery)):
                    raise RuntimeError('Pronunciada returned invalid speech scores')
                speech_quality=speech_assessment.audio or {}
                if speech_quality.get('retry_recommended') and (speech_quality.get('speech_s') or 0)<0.9:
                    raise RuntimeError('Pronunciada found too little clear speech')
                q.speech=SpeechEvidence(source='pronunciada_transcript_guided',
                    pronunciation=ra_delivery_points(speech_accuracy),oral_fluency=ra_delivery_points(speech_delivery),
                    words=[SpeechWord(word=w.text,pronunciation=round(100*w.prob,2),
                    pause_after_seconds=max(0,speech_assessment.words[i+1].start-w.end)
                    if i+1<len(speech_assessment.words) else 0) for i,w in enumerate(speech_assessment.words)])
                transcript_word_report=[{'word':w.text,'prob':float(w.prob),'start':float(w.start),'end':float(w.end),
                    'rating':'bad' if getattr(w,'omitted',False) or w.prob<0.5 else 'average' if w.prob<0.8 else 'good',
                    'pause_after_seconds':max(0,float(speech_assessment.words[i+1].start-w.end)) if i+1<len(speech_assessment.words) else 0}
                    for i,w in enumerate(speech_assessment.words)]
                if speech_quality.get('retry_recommended'):
                    transcript_speech_warning=f'Pronunciada detected short or mostly silent {q.type} audio; pronunciation and fluency estimates may be less reliable.'
            except (ImportError,RuntimeError,OSError,ValueError) as error:
                transcript_speech_warning=f'Pronunciada could not assess {q.type} audio ({type(error).__name__}); pronunciation and fluency remain pending unless experimental proxies are enabled.'
        if q.type in {'RA','RS'} and rms>=0.001:
            from pronunciada import Scorer
            with self._lock:
                if self._ra_model is None:
                    self._ra_model=Scorer('en', precision='fp32')
                assessment=self._ra_model.score((waveform,16000),q.reference)
            ra_report=assessment.to_dict()
            transcript=' '.join(word.text for word in assessment.words if not word.omitted)
            ra_report['coaching']=assessment.coaching(max_items=10)
            accuracy=assessment.scores.get('accuracy')
            delivery=assessment.scores.get('fluency',assessment.fluency)
            if not all(isinstance(value,(int,float)) and np.isfinite(value) and 0<=value<=1 for value in (accuracy,delivery)):
                raise RuntimeError('Pronunciada did not return valid accuracy and fluency scores')
            quality=assessment.audio or {}
            quality_issues=set(quality.get('issues',[]))
            short_audio_allowed=(quality.get('speech_s') or 0)>=0.9 and quality_issues <= {'too_short','mostly_silence'}
            if quality.get('retry_recommended',False) and not short_audio_allowed:
                if q.type=='RA':
                    raise ValueError('Pronunciada recommends retrying the recording: too little clear speech for reliable scoring.')
                rs_retry=', '.join(quality.get('issues',[])) or 'insufficient clear speech'
                transcript=' '.join(word.word.strip() for word in words) or transcript
                q=q.model_copy(update={'response':transcript})
                ra_report=None
            else:
                if quality.get('retry_recommended',False):
                    short_audio_warning=f'Pronunciada scored a short recording with {quality["speech_s"]:.2f} seconds of detected speech; audio quality flags: {", ".join(quality.get("issues",[]))}. Scores may be less reliable.'
                q.speech=SpeechEvidence(source='pronunciada',pronunciation=ra_delivery_points(accuracy),
                    oral_fluency=ra_delivery_points(delivery),words=[SpeechWord(word=w.text,
                    pronunciation=round(100*w.prob,2),pause_after_seconds=max(0,assessment.words[i+1].start-w.end)
                    if i+1<len(assessment.words) else 0) for i,w in enumerate(assessment.words)])
        if body.allow_proxy_scores and q.type in SPOKEN and q.type not in {'RA','RS'} and q.speech is None:
            q.speech=SpeechEvidence(source='uncalibrated_local_asr_and_timing_proxy',pronunciation=pronunciation,oral_fluency=fluency,
                words=[SpeechWord(word=w.word.strip(),pronunciation=round(100*w.probability,2),pause_after_seconds=gaps[i]) for i,w in enumerate(words)])
        if q.type in {'RA','RS'} and ra_report and q.speech is not None:
            # Presence is independent of pronunciation acceptability.
            detected_words = [word for word in assessment.words if not word.omitted]
            present_words = [word.text for word in assessment.words
                             if not word.omitted or (q.type=='RA' and detected_words and word.text.casefold() in RA_CONTENT_SHORT_WORDS)]
            q = q.model_copy(update={'response': ' '.join(present_words)})
        result = score_question(q, assessor)
        if q.type in {'DI','RL','SGD','RTS'}:
            result['details']['audio_assessment_reference']='recognized_transcript' if q.speech and q.speech.source=='pronunciada_transcript_guided' else None
            if q.speech and q.speech.source=='pronunciada_transcript_guided':
                result['method']='local_ai_content_with_pronunciada_audio_practice_scoring'
            if transcript_speech_warning:
                result['feedback'].append(transcript_speech_warning)
            content_source=('supplied situation prompt' if q.type=='RTS' else
                            'supplied image description' if q.type=='DI' else
                            'supplied discussion transcript' if q.type=='SGD' and q.reference.strip() else
                            'supplied discussion description' if q.type=='SGD' else
                            'supplied lecture transcript' if q.reference.strip() else 'supplied lecture description')
            if q.type=='RL':
                result['details']['content_source']='lecture_transcript' if q.reference.strip() else 'lecture_description'
                if not q.reference.strip():
                    result['feedback'].append('Only a lecture description was supplied; content relevance is less reliable without the full lecture transcript.')
            if q.type=='SGD':
                result['details']['content_source']='discussion_transcript' if q.reference.strip() else 'discussion_description'
                if not q.reference.strip():
                    result['feedback'].append('Only a discussion description was supplied; content relevance is less reliable without the full speaker transcript.')
            if q.type=='RTS':
                result['details']['content_source']='situation_prompt'
            result['feedback'].append(f'{q.type} pronunciation uses Pronunciada aligned to the recognized transcript. Recognition errors or omitted words are not measured as pronunciation errors; content is assessed separately against the {content_source}.')
        if rs_retry:
            result['details']['audio_retry_reason']=rs_retry
            result['details']['partial_asr_content_estimate']=result['traits'].get('content',{}).get('score')
            result['traits'].pop('content',None)
            result['pending_traits']=['content','pronunciation','oral_fluency']
            result['status']='pending'
            result['score']=None
            result['correctness']=None
        rs_content_source='pronunciada_word_presence'
        if q.type=='RS' and words and confidence>=0.85 and q.speech is not None:
            asr_response=' '.join(word.word.strip() for word in words)
            asr_result=score_question(q.model_copy(update={'response':asr_response}),assessor)
            # ASR alone can omit short or accented words. Only let it reduce
            # content when the reference alignment also missed a word, or
            # when the independent transcript shows a clear inversion.
            corroborated_omission=any(word.omitted for word in assessment.words)
            clear_inversion=bool(repeat_sentence_order_marks(q.reference,asr_response))
            if (corroborated_omission or clear_inversion) and asr_result['traits']['content']['score'] < result['traits']['content']['score']:
                result=asr_result
                transcript=asr_response
                rs_content_source='independent_asr_ordered_words_cross_check'
        if q.type in {'RA','RS'} and ra_report and q.speech is not None:
            missed_short = [row for row in result['details']['words']
                            if row['status'] == 'missed' and row['word'].casefold() in RA_CONTENT_SHORT_WORDS]
            if q.type=='RA' and detected_words and missed_short:
                for row in missed_short:
                    row['status'] = 'correct'
                    row.pop('color', None)
                details = result['details']
                details['edit_errors'] = max(0, details['edit_errors'] - len(missed_short))
                details['content_credited_words'] = min(details['content_raw_max'], details['content_credited_words'] + len(missed_short))
                result['traits']['content']['score'] = round(5 * details['content_credited_words'] / details['content_raw_max'], 2)
                result['score'] = round(sum(trait['score'] for trait in result['traits'].values()), 4)
                result['correctness'] = round(100 * result['score'] / result['max_score'], 4)
                result['feedback'] = [message for message in result['feedback'] if not message.startswith('Words missed:')]
                remaining = [row['word'] for row in details['words'] if row['status'] == 'missed']
                if remaining:
                    result['feedback'].append('Words missed: ' + ', '.join(remaining) + '. Check the recording and practice these words.')
            result['response'] = transcript
            result['details']['content_source'] = rs_content_source if q.type=='RS' else 'pronunciada_word_presence'
            if q.type=='RA':
                result['details']['content_short_word_allowance'] = sorted(RA_CONTENT_SHORT_WORDS)
            result['details']['pronunciada_detected_word_count'] = len(detected_words)
            if q.type=='RS':
                result['details']['content_match_count']=result['details'].get('ordered_match_count',0)
                result['details']['content_reference_word_count']=result['details'].get('reference_word_count',0)
            result['details']['content_limitation'] = 'Pronunciada reference word presence and independent ASR can both miss words. ASR lowers Repeat Sentence content only with at least 85% average word confidence and corroborating omitted words or a clear order inversion.' if q.type=='RS' else 'Reference word presence estimates may miss substitutions and insertions.'
        result['audio']={'transcript':transcript,'duration_seconds':round(duration,2),'rms':round(rms,5),
            'words_per_minute':round(wpm,2),'pause_ratio':round(pause_ratio,3),'recognition_confidence':round(confidence,3),
            'model':transcription_model,'proxy_scores_used':bool(q.speech and q.speech.source=='uncalibrated_local_asr_and_timing_proxy'),
            'words':[{'word':w.word.strip(),'start':w.start,'end':w.end,'recognition_confidence':w.probability} for w in words],
            'limitation':'Recognition confidence is not a pronunciation measurement; timing fluency and proxy scores need validation with human-rated recordings.'}
        if q.type in {'DI','RL','SGD','RTS'} and transcript_word_report:
            result['audio']['speech_words']=transcript_word_report
            delivery_pauses=[word['pause_after_seconds'] for word in transcript_word_report if word['pause_after_seconds']>=0.7]
            result['audio']['delivery_diagnostics']={
                'assessed_word_count':len(transcript_word_report),
                'pause_count_at_least_0_7_seconds':len(delivery_pauses),
                'longest_internal_pause_seconds':round(max(delivery_pauses,default=0),2),
                'source':'Pronunciada word timing; pauses are estimates',
            }
            if delivery_pauses:
                result['feedback'].append(f'Delivery: {len(delivery_pauses)} internal pause(s) of at least 0.7 seconds were detected. Review the marked transcript; oral fluency is assessed from audio, not from these counts alone.')
        if q.type in {'RA','RS'}:
            result['method']='recording_quality_retry' if rs_retry else 'pronunciada_audio_practice_scoring'
            result['audio']['pronunciada']=ra_report
            result['audio']['reference']=q.reference
            result['audio']['transcription_engine']='faster_whisper' if rs_retry or q.type=='RS' and rs_content_source=='independent_asr_ordered_words_cross_check' else 'pronunciada_reference_alignment'
            result['audio']['model']=result['audio']['transcription_engine']
            result['audio']['transcript_kind']='independent_asr_words' if rs_retry or q.type=='RS' and rs_content_source=='independent_asr_ordered_words_cross_check' else 'detected_reference_words'
            if not rs_retry:
                for key in ('recognition_confidence','words_per_minute','pause_ratio'):
                    result['audio'][key]=None
            if ra_report:
                report_words=ra_report.get('words',[])
                order_marks=set(repeat_sentence_order_marks(q.reference,' '.join(w.word.strip() for w in words))) if q.type=='RS' else set()
                content_words=[item for item in result['details'].get('words',[]) if item['status']!='extra'] if q.type=='RS' else []
                for i,item in enumerate(report_words):
                    item['pause_after_seconds']=max(0,report_words[i+1]['start']-item['end']) if i+1<len(report_words) else 0
                    item['rating']='bad' if item.get('omitted') or item['prob']<0.5 else 'average' if item['prob']<0.8 else 'good'
                    if q.type=='RS':
                        item['wrong_order']=i in order_marks and not item.get('omitted')
                        item['content_missed']=rs_content_source=='independent_asr_ordered_words_cross_check' and i<len(content_words) and content_words[i]['status']=='missed' and not item['wrong_order']
                result['audio']['reference_words']=report_words
                if q.type=='RS':
                    result['audio']['order_source']='faster_whisper_independent_transcript' if words else 'unavailable'
                    result['audio']['order_transcript']=' '.join(w.word.strip() for w in words)
                result['audio']['pronunciation_confidence']=float(np.mean([w['prob'] for w in report_words])) if report_words else None
                result['feedback'].extend(ra_report.get('warnings',[]))
                result['audio']['sound_feedback']=assessment.sound_feedback()

            result['audio']['proxy_scores_used']=False
            result['audio']['limitation']='Pronunciada rejected this recording; the transcript is from ASR and may miss spoken words.' if rs_retry else 'Detected words are copied from the reference when Pronunciada marks them present; this is not independent speech transcription.'
            if rs_retry:
                result['feedback'].append(f'Pronunciada could not reliably score this recording ({rs_retry}). Only part of the sentence was captured clearly. Record the complete sentence with less leading and trailing silence, then retry; content, pronunciation, and fluency are pending.')
            else:
                result['feedback'].append('Repeat Sentence content uses fractional practice points out of 3 from ordered word matches. The published Pearson content rubric uses whole-number bands; that band is also included in details. Pronunciation and oral fluency use Pronunciada.' if q.type=='RS' else 'Content uses Pronunciada reference word presence. Pronunciation and oral fluency map directly from Pronunciada to /5. These are practice estimates.')
            if short_audio_warning:
                result['feedback'].append(short_audio_warning)
            result['skill_analysis']=read_aloud_skills(confidence,fluency,pace,wpm,bool(words),body.allow_proxy_scores)
            for key in ('recognition_confidence','speed'):
                result['skill_analysis']['metrics'][key].update(percent=None,status='unavailable',explanation='This assessment does not provide independent recognition confidence or speaking pace here.')
            result['skill_analysis']['description']='Pronunciada could not reliably assess this recording; content uses an ASR transcript and pronunciation and fluency are unavailable unless experimental proxies were requested.' if rs_retry else 'Pronunciada assesses pronunciation, fluency and available word stress from audio. Content and the displayed detected words use Pronunciada reference alignment.'
            for metric,trait in (('pronunciation_accuracy','pronunciation'),('fluency','oral_fluency')):
                value=result['traits'].get(trait,{}).get('score') if not rs_retry else None
                result['skill_analysis']['metrics'][metric].update(percent=round(20*value,1) if value is not None else None,
                    status='estimated' if value is not None else 'unavailable',explanation='Audio assessment mapped to the /5 practice scale.')
            stress_values=[item['stress_prob'] for item in (ra_report or {}).get('words',[])
                if isinstance(item.get('stress_prob'),(int,float)) and np.isfinite(item['stress_prob']) and 0<=item['stress_prob']<=1 and not item.get('omitted')]
            result['skill_analysis']['metrics']['stress']={
                'label':'Word stress',
                'percent':round(100*float(np.mean(stress_values)),1) if stress_values else None,
                'status':'estimated' if stress_values else 'unavailable',
                'method':'pronunciada_word_stress',
                'assessed_words':len(stress_values),
                'explanation':'Mean Pronunciada stress acceptability for words with a stress estimate. It is a diagnostic, not a separate PTE score.' if stress_values else 'Pronunciada did not return usable word stress estimates.'}
        if body.allow_proxy_scores and q.type not in {'RA','RS'} and q.speech is not None and q.speech.source=='uncalibrated_local_asr_and_timing_proxy':
            result['method']='uncalibrated_audio_practice_proxy'
            result['feedback'].append('Audio trait scores and colors are uncalibrated ASR/timing proxies.')
        result['feedback']=learner_feedback(result['feedback'],q.type)
        return result
