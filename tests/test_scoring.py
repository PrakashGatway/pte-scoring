import base64, io, wave
import pytest
from fastapi.testclient import TestClient
from pte.models import Question, Attempt
from pte.engine import score_question, build_report, form_score
from pte.config import TARGETS, RUBRICS, SPOKEN
from pte.llm import AssessmentUnavailable, complete_feedback
from pte.api import app

class NoLLM:
    def assess(self,*args): raise AssessmentUnavailable('Test LLM disabled')
class FullLLM:
    def assess(self,q,traits): return {'traits':traits,'feedback':['Test fixture, not real inference.']}

def q(t,**kw): return Question(id='test',type=t,**kw)

@pytest.mark.parametrize('t',['MCM_R','MCM_L','HIW'])
def test_negative_marking(t):
    r=score_question(q(t,correct=['a','b'],response=['a','x']))
    assert r['score']==0 and r['details']['penalty']==1

@pytest.mark.parametrize('response,expected',[(['1','2','4','3','5'],4),(['1','2','3','4','5'],1),(['4','5','3','1','2'],1),(['1','2','5','3','4'],1)])
def test_order_pairs(response,expected):
    assert score_question(q('RO',correct=['1','2','4','3','5'],response=response))['score']==expected

def test_dictation_duplicate_and_extra():
    r=score_question(q('WFD',reference='the cat and the dog',response='the cat the the extra'))
    assert r['score']==3 and r['max_score']==5
    assert sum(x['status']=='extra' for x in r['details']['words'])==2

@pytest.mark.parametrize('t',['FIB','FIB_DD','FIB_L'])
def test_blanks(t):
    assert score_question(q(t,correct=['cat','dog'],response=['CAT']))['score']==1

def test_read_aloud_insertions_and_pending_audio():
    r=score_question(q('RA',reference='the cat sat',response='the big cat sat'))
    assert r['traits']['content']['score']==pytest.approx(3.33) and r['traits']['content']['max']==5
    assert r['details']['content_credited_words']==2 and r['details']['content_raw_max']==3
    assert r['correctness'] is None
    assert 'pronunciation' in r['pending_traits']

def test_repeat_sentence_partial():
    r=score_question(q('RS',reference='they have enough work to keep them going',response='they have enough work'))
    assert r['traits']['content']['score']==1.5

@pytest.mark.parametrize('written,spoken', [
    ('13', 'thirteen'),
    ('12,34,567', 'twelve lakh thirty four thousand five hundred and sixty seven'),
    ('12 million', '12,000,000'),
    ('TV', 'television'),
    ('T.V.', 'television'),
    ('fridges', 'refrigerators'),
    ('colour', 'color'),
    ("don't", 'do not'),
])
def test_read_aloud_equivalent_forms(written, spoken):
    for reference, response in [(written, spoken), (spoken, written)]:
        result = score_question(q('RA', reference=reference, response=response))
        assert result['traits']['content']['score'] == 5

@pytest.mark.parametrize('spoken', ['fourteen televisions', 'thirteen radios', 'thirteen television'])
def test_read_aloud_distinct_forms(spoken):
    result = score_question(q('RA', reference='13 TVs', response=spoken))
    assert result['traits']['content']['score'] == 2.5

@pytest.mark.parametrize('response,pronunciation,fluency,expected',[
    ('the cat sat here',5,5,15),
    ('the cat sat here',0,0,5),
    ('the cat sat here',5,0,10),
    ('the cat sat',2.5,5,11.25),
    ('unrelated words',5,5,0),
    ('',5,5,0),
])
def test_read_aloud_normalizes_content_to_a_five_point_practice_scale(response,pronunciation,fluency,expected):
    r=score_question(q('RA',reference='the cat sat here',response=response,
        speech={'source':'test_fixture','pronunciation':pronunciation,'oral_fluency':fluency}))
    assert r['score']==expected
    assert r['max_score']==15
    assert r['traits']['content']['max']==5
    assert r['traits']['pronunciation']['max']==5
    assert r['traits']['oral_fluency']['max']==5
    assert r['method']=='normalized_read_aloud_practice_scale'

def test_read_aloud_audio_traits_remain_pending_without_acoustic_evidence():
    r=score_question(q('RA',reference='the cat sat',response='the cat sat'))
    assert r['score'] is None
    assert r['pending_traits']==['pronunciation','oral_fluency']

def test_other_types_keep_raw_scores():
    r=score_question(q('WFD',reference='the cat',response='the cat'))
    assert r['score']==r['max_score']==2

def test_published_writing_form_bands():
    assert form_score('SWT','This single sentence captures the main ideas in a clear and complete summary.')==1
    assert form_score('SWT','This short sentence. This makes two sentences.')==0
    sentence='Useful ideas help readers understand the topic.'
    assert form_score('SST',' '.join([sentence]*5))==0
    assert form_score('SST',' '.join([sentence]*6))==1
    assert form_score('SST',' '.join([sentence]*8))==2
    assert form_score('SST',' '.join([sentence]*11))==1
    assert form_score('SST',' '.join([sentence]*15))==0
    assert form_score('WE',' '.join([sentence]*18))==1
    assert form_score('WE',' '.join([sentence]*29))==2
    assert form_score('WE',' '.join([sentence]*55),False)==0


def test_writing_practice_has_no_upper_word_limit_and_reports_official_form():
    swt=lambda count: ' '.join(['Libraries']+['support']*(count-1))+'.'
    essay=lambda count: ' '.join(['Business']+['meetings']*(count-1))+'.'
    assert form_score('SWT','Libraries support learning through shared resources')==1
    assert form_score('SWT',swt(80))==1
    assert form_score('SWT',swt(80),False)==0
    assert form_score('SWT',swt(81))==1
    assert form_score('SWT',swt(250))==1
    assert form_score('WE',essay(305))==2
    assert form_score('WE',essay(305),False)==1
    assert form_score('WE',essay(385))==2
    assert form_score('WE',essay(385),False)==0
    assert form_score('WE',essay(386))==2
    assert form_score('WE',essay(700))==2


def test_writing_form_zero_still_gets_ai_diagnostic_feedback():
    class DiagnosticAssessor:
        called=False
        def assess(self,question,traits):
            self.called=True
            return {'traits':{name:0 for name in traits},
                    'feedback':['The answer is too long; remove repeated details to fit the task.'],
                    'writing_edits':[]}
    assessor=DiagnosticAssessor()
    response=' '.join(['The passage discusses books']*21)+'. Another sentence follows.'
    result=score_question(q('SWT',reference='Libraries help students learn through books.',response=response),assessor)
    assert assessor.called
    assert result['score']==0 and result['traits']['form']['score']==0
    assert result['details']['ai_assessment_status']=='diagnostic_only'
    assert any('one complete sentence' in message for message in result['feedback'])
    assert not any('required word range' in message for message in result['feedback'])
    assert any('remove repeated details' in message for message in result['feedback'])
    uncapped=score_question(q('SWT',reference='Libraries help students learn through books.',
                               response=' '.join(['Libraries']+['support']*79)+'.'),FullLLM())
    assert uncapped['status']=='scored' and uncapped['traits']['form']['score']==1
    assert uncapped['details']['official_form_score']==0
    assert uncapped['details']['form_practice_upper_limit_removed'] is True


def test_writing_feedback_rejects_false_omission_claims():
    from pte.writing import verified_writing_feedback
    response='Scientific applications in medicine and genetics are important.'
    feedback=['The response omits the mention of scientific applications in medicine and genetics.',
              'The response omits how animals use light for camouflage.']
    assert verified_writing_feedback(feedback,response)==[feedback[1]]


def test_sst_feedback_does_not_call_present_details_missing():
    from pte.writing import verified_sst_feedback
    response=('Urban trees cool streets and improve air quality while making walking more pleasant. '
              'Young trees need water, healthy soil, and protection from construction damage.')
    false_claims=[
        'The response omits the specific benefit of making neighborhoods more pleasant for walking.',
        'The response does not mention the need for water, healthy soil, and protection from construction damage.']
    result=verified_sst_feedback(false_claims,response,3)
    assert len(result)==1 and 'omits' not in result[0] and 'does not mention' not in result[0]
    true_claim='The response omits the effect of shading and evaporation on summer temperature.'
    assert verified_sst_feedback([true_claim],response,3)==[true_claim]


def test_writing_annotations_catch_clear_errors_without_marking_valid_phrases():
    from pte.writing import local_grammar_edits, writing_annotations
    response=('They consider to meet online because it save time for all business planner. '
              'They meet at a same time on online platform. Business meeting are common. '
              'It also save money. Let it save the file.')
    rules=local_grammar_edits(response)
    replacements={(edit['original'],edit['replacement']) for edit in rules}
    assert {('save','saves'),('planner','planners'),('a','the'),
            ('on online platform','on an online platform'),('meeting','meetings')} <= replacements
    assert sum(edit['original']=='save' for edit in rules)==2
    assert not any(edit['start']>=response.index('Let it save') for edit in rules)
    assert all(response[edit['start']:edit['end']]==edit['original'] for edit in rules)
    edits,source=writing_annotations(response,[])
    assert 'local_grammar_rules' in source
    assert len(edits)>=len(rules)
    assert not local_grammar_edits('Let it save the file. Meeting online is useful. The business meeting is today.')


def test_writing_still_marks_local_errors_when_ai_is_unavailable(monkeypatch):
    monkeypatch.setattr('pte.writing.local_language_edits',lambda response:([],'unavailable'))
    response='It save time for all business planner. '+'Online meetings help teams communicate. '*30
    result=score_question(q('WE',prompt='Discuss online meetings.',response=response),NoLLM())
    assert result['status']=='pending'
    assert result['details']['ai_assessment_status']=='unavailable'
    assert result['writing']['annotation_source']=='local_grammar_rules'
    assert {'save','planner'} <= {edit['original'] for edit in result['writing']['edits']}


def test_sst_returns_exact_inline_corrections_without_changing_score(monkeypatch):
    monkeypatch.setattr('pte.writing.local_language_edits',lambda response:([],'unavailable'))
    response=('It save time for all business planner. '
              'The lecture explains how online meetings help people in distant locations communicate. '
              'It describes the advantages of remote work, including reduced travel, flexible schedules, '
              'and opportunities for teams to cooperate across different regions. '
              'The speaker also notes that organizations should plan meetings carefully and support staff.')
    result=score_question(q('SST',reference='Online meetings save travel time and support cooperation.',
                            response=response),FullLLM())
    assert result['status']=='scored' and result['score']==12
    assert result['writing']['annotation_source']=='local_grammar_rules'
    assert {edit['original'] for edit in result['writing']['edits']} >= {'save','planner'}
    assert all(response[edit['start']:edit['end']]==edit['original'] for edit in result['writing']['edits'])

def test_semantic_assessor_uses_stronger_default_and_complete_feedback():
    from pte.llm import LocalAssessor
    assessor=LocalAssessor()
    assert assessor.model_path('SWT').endswith('qwen2.5-3b-instruct-q4_k_m.gguf')
    assert assessor.model_path('RL').endswith('qwen2.5-3b-instruct-q4_k_m.gguf')
    assert complete_feedback(['A complete, specific sentence.'])==['A complete, specific sentence.']
    assert complete_feedback(['Your structure is clear,'],{'content':4},'SWT')==['Your sentence covers the passage’s main ideas; keep it concise and focused.']
    assert complete_feedback([],{'content':2},'SWT')==['Add the missing central ideas and show how they relate in one concise summary sentence.']
    assert complete_feedback(['Grammar needs improvement.'],{'content':4,'grammar':2,'vocabulary':1},'SWT')==['Use more precise vocabulary to express your ideas clearly.']
    assert complete_feedback(['Accurate summary with minor omissions.'],{'content':4,'grammar':2,'vocabulary':2},'SWT')==['Your response meets the full marks for the assessed traits; retain its clear, accurate wording.']

def test_read_aloud_summary_in_api_and_attempt():
    payload={'id':'ra','type':'RA','reference':'the cat sat here','response':'the cat sat',
             'speech':{'source':'test_fixture','pronunciation':2.5,'oral_fluency':5}}
    client=TestClient(app)
    response=client.post('/v1/score-question',json=payload)
    assert response.status_code==200
    assert response.json()['score']==11.25
    attempt=client.post('/v1/score-attempt',json={'attempt_id':'a','questions':[payload]})
    assert attempt.json()['questions'][0]['score']==11.25

def test_invalid_form_no_llm():
    r=score_question(q('WE',prompt='Discuss education',response='too short'),NoLLM())
    assert r['score']==0 and r['status']=='scored'

@pytest.mark.parametrize('kind,context',[('SWT',{'reference':'Libraries help people learn.'}),('WE',{'prompt':'Discuss education.'})])
def test_writing_metadata_and_pending(kind,context):
    text='Libraries help people learn by providing free books and quiet study spaces.' if kind=='SWT' else ' '.join(['Education helps communities to develop useful skills.']*30)
    r=score_question(q(kind,response=text,**context),NoLLM())
    assert r['writing']['response']==text
    assert r['writing']['word_count']>0
    assert r['writing']['score_kind']=='practice_estimate_using_published_rubric'
    assert 'practice_score_10_90' not in r['writing']
    assert r['pending_traits'] and r['status']=='pending'
    full=score_question(q(kind,response=text,**context),FullLLM())
    assert full['score']==sum(t['score'] for t in full['traits'].values())
    assert 'audio' not in full

def test_writing_empty_and_invalid_form():
    for response in ['', 'Too short.', 'One sentence is here. Another sentence is also here.']:
        r=score_question(q('SWT',reference='Libraries support education.',response=response),NoLLM())
        assert r['score']==0

def test_writing_zero_content_gate():
    class Irrelevant:
        def assess(self,q,traits): return {'traits':{k:0 if k=='content' else v for k,v in traits.items()},'feedback':['Unrelated to the source.']}
    r=score_question(q('SWT',reference='Libraries provide books.',response='Bananas are delicious and football is a popular sport.'),Irrelevant())
    assert r['score']==0
    assert all(trait['score']==0 for trait in r['traits'].values())


@pytest.mark.parametrize('kind,context,response',[
    ('SWT',{'reference':'Online meetings save travel time and help teams collaborate.'},
     'Online meetings save travle time and help teams collaborate.'),
    ('WE',{'prompt':'Discuss the benefits of online meetings.'},
     ' '.join(['Online meetings save travle time and help teams collaborate.']*26)),
])
def test_writing_edits_are_exact_and_tips_use_scored_traits(kind,context,response):
    from pte.writing import verified_edits
    assert verified_edits('The cat is here.',[{'kind':'substitute','category':'grammar','original':'dog',
        'replacement':'cat','explanation':'Wrong word.'}])==[]
    assert verified_edits('The cat is here.',[{'kind':'insert','category':'word_choice',
        'original':'The cat is here','replacement':'The cat is now here with a lot more words',
        'explanation':'Unnecessary rewrite.'}])==[]
    class WritingAssessor:
        def assess(self,question,maximum):
            return {'traits':{name:min(limit,3) for name,limit in maximum.items()},
                    'feedback':['The answer addresses the task.'],
                    'writing_edits':[{'kind':'substitute','category':'spelling','original':'travle',
                        'replacement':'travel','explanation':'The letters are transposed.'},
                        {'kind':'delete','category':'grammar','original':'not in response',
                        'replacement':'','explanation':'This is not in the answer.'}]}
    result=score_question(q(kind,response=response,**context),WritingAssessor())
    assert result['status']=='scored'
    assert result['traits']['content']['score']==3
    assert result['writing']['edits']
    edit=result['writing']['edits'][0]
    assert response[edit['start']:edit['end']]=='travle'
    assert result['writing']['improvement_tips']['spelling_issues_marked']==len(result['writing']['edits'])
    assert result['writing']['improvement_tips']['vocabulary_range_percent']==100

def test_bundled_model_cannot_award_misleading_writing_scores(monkeypatch):
    from pte.llm import LocalAssessor
    monkeypatch.setenv('PTE_MODEL_PATH','models/qwen/qwen2.5-0.5b-instruct-q5_k_m.gguf')
    monkeypatch.delenv('PTE_WRITING_MODEL_PATH',raising=False)
    monkeypatch.setenv('PTE_LLM_PROVIDER','llama_cpp')
    r=score_question(q('SWT',reference='Libraries provide books.',response='Bananas are delicious and football is a popular sport.'),LocalAssessor())
    assert r['status']=='pending'
    assert r['status']=='pending'
    assert 'failed relevance checks' in r['details']['assessment_error']
    assert all('model' not in message.lower() for message in r['feedback'])

def test_llm_unavailable_not_fake_score():
    r=score_question(q('DI',prompt='A chart of rising sales',response='The sales increase.'),NoLLM())
    assert r['status']=='pending' and r['score'] is None

def test_di_brief_chart_answer_gets_partial_credit_without_full_marks():
    from pte.models import SpeechEvidence
    speech=SpeechEvidence(source='test',pronunciation=4,oral_fluency=4)
    prompt='A bar chart of holiday gift purchases: Christmas 120,000 and Valentine Day 40,000.'
    generic=score_question(q('DI',prompt=prompt,
        response='This graph shows information about gift purchases. We can see that it is interesting.',speech=speech),FullLLM())
    assert generic['traits']['content']['score']==4
    assert generic['details']['content_cap']
    template=score_question(q('DI',prompt=prompt,
        response='This graph shows information about the image. We can see that it is interesting.',speech=speech),FullLLM())
    assert template['traits']['content']['score']==0
    assert template['score']==0
    specific=score_question(q('DI',prompt=prompt,
        response='Christmas is highest at 120,000 and Valentine Day is lowest at 40,000.',speech=speech),FullLLM())
    assert specific['traits']['content']['score']==6
    assert 'content_cap' not in specific['details']

def test_di_key_chart_coverage_can_receive_full_content():
    class FourLLM:
        def assess(self, question, traits):
            return {'traits':{'content':4},'feedback':['The response omits the Mothers Day value.']}
    prompt=('A bar chart compares holiday gift purchases: Christmas 120,000, '
            'Mothers Day 80,000, Fathers Day 60,000, Valentines Day 40,000. '
            'Christmas is highest and Valentines Day is lowest.')
    answer=('The chart compares holiday gift purchases. Christmas is highest at 120,000 '
            'while Valentines Day is lowest at 40,000. Mothers Day is 80,000.')
    result=score_question(q('DI',prompt=prompt,response=answer),FourLLM())
    assert result['traits']['content']['score']==6
    assert result['details']['content_adjustment']
    assert not any('omits' in item for item in result['feedback'])
    sparse=score_question(q('DI',prompt=prompt,response='The chart shows gift purchases. Christmas is highest.'),FourLLM())
    assert sparse['traits']['content']['score']==5
    assert sparse['details']['content_partial_credit']
    topic=score_question(q('DI',prompt=prompt,response='The chart shows gift purchases.'),FourLLM())
    assert topic['traits']['content']['score']==4
    class TwoLLM:
        def assess(self, question, traits):
            return {'traits':{'content':2},'feedback':['A correct value is given, but detail is limited.']}
    one_value=score_question(q('DI',prompt=prompt,response='Christmas has 120,000 gift purchases.'),TwoLLM())
    assert one_value['traits']['content']['score']==4
    assert one_value['details']['content_partial_credit']

def test_retell_lecture_relevance_controls_content_score():
    class RelevanceLLM:
        def assess(self, question, traits):
            relevance=2 if 'evaporation' in question.response else 1 if 'trees' in question.response else 0
            content=6 if 'drought maintenance' in question.response else 1 if question.response=='The lecture was about trees.' else 5
            return {'traits':{'content':content,'relevance':relevance},'feedback':['The response covers some lecture points.']}
    lecture=('Urban trees lower temperatures through shade and evaporation. '
             'Trees absorb air pollutants, improving public health. '
             'Cities should plant diverse native species and maintain them during drought.')
    complete=score_question(q('RL',reference=lecture,
        response='Urban trees cool cities through shade and evaporation, remove air pollution, and need native species with drought maintenance.'),RelevanceLLM())
    assert complete['traits']['content']['score']==6
    assert complete['details']['lecture_relevance']['score']==2
    class LowButRelevantLLM:
        def assess(self, question, traits):
            return {'traits':{'content':3,'relevance':2},'feedback':['The retelling gives a correct central idea.']}
    paraphrase=score_question(q('RL',reference=lecture,
        response='The speaker explains how city trees cool the air by blocking sunlight and releasing moisture.'),LowButRelevantLLM())
    assert paraphrase['traits']['content']['score']==5.5
    assert paraphrase['details']['content_adjustment']
    partial=score_question(q('RL',reference=lecture,
        response='The lecture was about trees.'),RelevanceLLM())
    assert partial['traits']['content']['score']==2.2
    class OnePointLLM:
        def assess(self, question, traits):
            return {'traits':{'content':3,'relevance':1},'feedback':['A lecture point is explained.']}
    one_point=score_question(q('RL',reference=lecture,
        response='City trees make streets cooler by giving shade.'),OnePointLLM())
    assert one_point['traits']['content']['score']==5.5
    unrelated=score_question(q('RL',reference=lecture,
        response='The lecture was about computers.'),RelevanceLLM())
    assert unrelated['traits']['content']['score']==0

def test_retell_lecture_noisy_transcript_gets_partial_topic_credit():
    class LowRelevanceLLM:
        def assess(self, question, traits):
            return {'traits':{'content':1,'relevance':1},'feedback':['The lecture argument is unclear.']}
    lecture='Social media drives people to seek reassurance about self-worth; healing requires going upstream to early experiences.'
    transcript='Social media interactions matter, and we have to go upstream.'
    result=score_question(q('RL',reference=lecture,response=transcript),LowRelevanceLLM())
    assert result['traits']['content']['score']==4.4
    assert result['details']['content_before_ease']==4
    assert result['details']['content_adjustment']=='lecture-specific terms credited in a partial retelling'

def test_group_discussion_content_ease_is_capped_and_zero_stays_zero():
    class Assessment:
        def __init__(self,score): self.score=score
        def assess(self,question,traits):
            return {'traits':{'content':self.score},'feedback':['Discussion assessed.']}
    reference='Speaker one prefers notes. Speaker two prefers mind maps.'
    full=score_question(q('SGD',reference=reference,response='Both speakers compare study methods.'),Assessment(5))
    assert full['traits']['content']=={'score':5.5,'max':6}
    zero=score_question(q('SGD',reference=reference,response='This is about sports.'),Assessment(0))
    assert zero['traits']['content']=={'score':0,'max':6}

def test_partial_attempt_never_full_score():
    a=Attempt(attempt_id='a',questions=[q('WFD',reference='a cat',response='a cat')])
    r=build_report(a,NoLLM())
    assert 'practice_score_10_90' not in r['report']['overall']
    assert r['report']['writing']['partial_correctness']==100

def test_validation():
    with pytest.raises(ValueError): q('RO',correct=['a','b'],response=['a','a'])
    with pytest.raises(ValueError): q('MCS_R',correct='a',response='unknown',options=['a','b'])
    with pytest.raises(ValueError): q('WFD',reference='',response='hello')

def test_targets_and_duplicate_ids():
    with pytest.raises(ValueError): Attempt(attempt_id='a',questions=[q('ASQ',correct='a',response='a')],targets={'ASQ':101})
    with pytest.raises(ValueError): Attempt(attempt_id='a',questions=[q('ASQ',correct='a',response='a')]*2)

def test_all_22_types_and_independent_overall():
    questions=[]
    for t in TARGETS:
        if t in {'FIB','FIB_DD','FIB_L','MCM_R','MCM_L','HIW'}: item=q(t,correct=['a','b'],response=['a','b'])
        elif t=='RO': item=q(t,correct=['1','2','3'],response=['1','2','3'])
        elif t in {'ASQ','MCS_R','MCS_L','HCS','SMW'}: item=q(t,correct='a',response='a')
        elif t in {'RA','RS','WFD'}: item=q(t,reference='they have work',response='they have work')
        elif t=='WE': item=q(t,prompt='Discuss work',response=' '.join(['Work is useful.']*70))
        elif t=='SWT': item=q(t,reference='Work helps people',response='Work helps people to earn money and learn new skills.')
        elif t=='SST': item=q(t,reference='Work helps people',response=' '.join(['Work is useful.']*20))
        else: item=q(t,prompt='Discuss work',response='Work is useful.')
        item.id=t
        if t in SPOKEN:
            from pte.models import SpeechEvidence
            item.speech=SpeechEvidence(source='test_fixture',pronunciation=5,oral_fluency=5)
        if t=='DI': item.skipped=True
        questions.append(item)
    report=build_report(Attempt(attempt_id='all',questions=questions),FullLLM())
    assert len(report['questions'])==22
    assert all(r['status']=='scored' for r in report['questions'])
    assert all(m['complete'] for m in report['report'].values())
    overall=report['report']['overall']['correctness']
    average=sum(report['report'][s]['correctness'] for s in ['speaking','writing','reading','listening'])/4
    assert abs(overall-average)>1

def test_api_auth_validation(monkeypatch):
    client=TestClient(app)
    monkeypatch.setenv('PTE_SERVICE_KEY','test-secret')
    assert client.post('/v1/score-question',json={'id':'a','type':'bad'}).status_code==401
    assert client.post('/v1/score-question',headers={'X-Service-Key':'test-secret'},json={'id':'a','type':'bad'}).status_code==422

def test_gre_analytical_writing_endpoint_returns_half_point_score(monkeypatch):
    from pte.api import assessor
    monkeypatch.setattr(assessor,'assess',lambda question,traits:{'traits':{'overall_quality':9},'feedback':['Your position is clear and supported with relevant examples.']})
    response=TestClient(app).post('/v1/gre/analytical-writing',json={
        'prompt':'Universities should require students to take courses outside their fields.',
        'instructions':'Write an essay discussing the extent to which you agree.',
        'response':'I partly agree because interdisciplinary courses broaden perspectives.'})
    assert response.status_code==200
    assert response.json()['score']==4.5
    assert response.json()['max_score']==6
    assert response.json()['question_type']=='GRE Analyze an Issue'

def test_gre_blank_response_is_no_score():
    response=TestClient(app).post('/v1/gre/analytical-writing',json={'prompt':'Discuss this claim.','response':' '})
    assert response.status_code==200
    assert response.json()['status']=='no_score'
    assert response.json()['score'] is None

def test_chat_endpoint_uses_configured_assessor(monkeypatch):
    from pte.api import assessor
    seen={}
    def fake_chat(message,history,prompt):
        seen.update(message=message,history=history,prompt=prompt)
        return 'The answer is 42.'
    monkeypatch.setattr(assessor,'chat',fake_chat)
    response=TestClient(app).post('/v1/chat',json={
        'message':'Create a study plan.','prompt':'Exam: IELTS; target band: 7; test date: December.',
        'history':[{'role':'user','content':'Question'}]})
    assert response.status_code==200
    assert response.json()['answer']=='The answer is 42.'
    assert seen['prompt']=='Exam: IELTS; target band: 7; test date: December.'

def test_silent_audio_no_hallucination():
    client=TestClient(app); stream=io.BytesIO()
    with wave.open(stream,'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b'\0\0'*16000)
    result=client.post('/v1/score-audio',json={'question':{'id':'a','type':'RA','reference':'Hello world'},'audio_base64':base64.b64encode(stream.getvalue()).decode()})
    assert result.status_code==200
    assert result.json()['audio']['transcript']=='' and result.json()['score']==0

def test_invalid_audio():
    client=TestClient(app)
    assert client.post('/v1/score-audio',json={'question':{'id':'a','type':'RA','reference':'Hi'},'audio_base64':'invalid!'}).status_code==422

def test_read_aloud_skill_diagnostics():
    from pte.audio import read_aloud_skills
    metrics=read_aloud_skills(.98,4.4,.9,250,True,True)['metrics']
    assert metrics['pronunciation_accuracy']['percent'] is None
    assert metrics['pronunciation_accuracy']['status']=='unavailable'
    assert metrics['recognition_confidence']['percent']==98
    assert metrics['fluency']['percent']==88
    assert metrics['speed']['percent']==90
    assert metrics['speed']['words_per_minute']==250
    assert metrics['stress']['percent'] is None
    assert metrics['stress']['status']=='unavailable'

@pytest.mark.parametrize('has_speech,enabled',[(False,True),(True,False),(False,False)])
def test_skill_diagnostics_require_audio_but_not_scoring_opt_in(has_speech,enabled):
    from pte.audio import read_aloud_skills
    metrics=read_aloud_skills(.98,4.4,.9,250,has_speech,enabled)['metrics']
    assert metrics['pronunciation_accuracy']['percent'] is None
    assert metrics['pronunciation_accuracy']['status']=='unavailable'
    if has_speech:
        assert metrics['recognition_confidence']['percent']==98
        assert metrics['fluency']['percent']==88
        assert metrics['speed']['percent']==90
    else:
        assert all(m['percent'] is None for m in metrics.values())
