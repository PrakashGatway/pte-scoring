import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from difflib import SequenceMatcher
from .config import RUBRICS, WEIGHTS, TARGETS, SECTIONS, SPOKEN
from .llm import OllamaAssessor, AssessmentUnavailable
from .writing import verified_writing_feedback, verified_sst_feedback, writing_annotations, improvement_tips
from .feedback import learner_feedback

_sst_annotation_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='sst-annotations')

def tokens(text):
    return re.findall(r"[\w]+(?:['’][\w]+)*",text.casefold())

def di_content_cap(prompt, response):
    """Reserve zero for empty templates while allowing useful short chart answers."""
    if not re.search(r'\b(chart|graph|table|plot|diagram)\b', prompt, re.I):
        return None
    spoken=tokens(response)
    generic={'this','the','a','an','graph','chart','table','plot','diagram','image','picture',
             'shows','show','information','about','it','is','interesting','we','can','see',
             'that','there','are','some','data','and','overall','however','furthermore',
             'in','of','to','from','for','very','as','well','also'}
    if set(spoken)<=generic:
        return 0
    if len(spoken)>22 or any(any(char.isdigit() for char in word) for word in spoken):
        return None
    if set(spoken) & {'highest','lowest','larger','smaller','higher','lower','increase','increases',
                      'decrease','decreases','rising','falling','rises','falls','most','least',
                      'more','less','compared','comparison','trend','peaks','peak'}:
        return None
    if set(spoken) & set(_NUMBER_VALUES):
        return None
    return 4

def di_chart_coverage(prompt, response):
    """Recognize a well-supported chart summary without requiring every value."""
    if not re.search(r'\b(chart|graph|table|plot)\b', prompt, re.I):
        return False
    expected=set(re.findall(r'\b\d[\d,]*(?:\.\d+)?\b', prompt))
    stated=set(re.findall(r'\b\d[\d,]*(?:\.\d+)?\b', response))
    normalize=lambda values: {value.replace(',','') for value in values}
    expected,stated=normalize(expected),normalize(stated)
    if len(expected)<3 or len(expected & stated)<max(2,(2*len(expected)+2)//3):
        return False
    if stated-expected:
        return False
    expected_terms={word for word in tokens(prompt) if len(word)>=5 and not word.isdigit()}
    stated_terms={word for word in tokens(response) if len(word)>=5 and not word.isdigit()}
    if len(expected_terms & stated_terms)<3:
        return False
    comparisons={'highest','lowest','higher','lower','most','least','increase','decrease','rising','falling'}
    return bool(set(tokens(response)) & comparisons)

def di_supported_detail(prompt, response):
    """Confirm a chart fact before adding partial credit."""
    if not re.search(r'\b(chart|graph|table|plot|diagram)\b', prompt, re.I):
        return False
    prompt_numbers={value.replace(',','') for value in re.findall(r'\b\d[\d,]*(?:\.\d+)?\b',prompt)}
    response_numbers={value.replace(',','') for value in re.findall(r'\b\d[\d,]*(?:\.\d+)?\b',response)}
    if response_numbers:
        return bool(prompt_numbers & response_numbers) and not response_numbers-prompt_numbers
    comparison={'highest','lowest','higher','lower','most','least','increase','decrease','rising','falling'}
    shared=set(tokens(prompt)) & set(tokens(response))
    generic={'chart','graph','table','plot','diagram','image','shows','information','about','data','highest','lowest'}
    return bool(set(tokens(response)) & comparison and shared-generic)

def rl_complete_coverage(lecture, response):
    """Confirm broad coverage when the AI gives a relevant retelling 5/6."""
    segments=[part for part in re.split(r'(?<=[.!?])\s+', lecture.strip()) if part.strip()]
    if len(segments)<2:
        return False
    common={'about','also','and','are','because','during','explains','from','have',
            'into','lecture','more','should','that','their','them','there','these',
            'this','through','with','would'}
    def terms(text):
        return {word[:5] if len(word)>=5 else word for word in tokens(text)
                if len(word)>=4 and word not in common}
    spoken=terms(response)
    assessed=0
    for segment in segments:
        expected=terms(segment)
        if len(expected)<2:
            continue
        assessed+=1
        if len(expected & spoken)<max(2,(len(expected)+3)//4):
            return False
    return assessed>=2

def rl_shared_elements(lecture, response):
    """Count distinctive lecture terms recovered from a noisy transcript."""
    generic={'about','also','and','are','because','during','from','have','into',
             'lecture','presentation','speaker','that','their','there','these',
             'this','through','with','would'}
    source={word for word in tokens(lecture) if len(word)>=4 and word not in generic}
    spoken={word for word in tokens(response) if len(word)>=4 and word not in generic}
    return len(source & spoken)

_SMALL_NUMBERS = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
_TENS = 'twenty thirty forty fifty sixty seventy eighty ninety'.split()
_NUMBER_VALUES = {word: n for n, word in enumerate(_SMALL_NUMBERS)}
_NUMBER_VALUES.update({word: 10*n for n, word in enumerate(_TENS, start=2)})

_SCALES = {'thousand': 10**3, 'lakh': 10**5, 'million': 10**6,
           'crore': 10**7, 'billion': 10**9, 'trillion': 10**12}
# Common short forms (Cambridge Dictionary entries for television, refrigerator,
# and advertisement). Keep singular and plural distinct.
_SHORT_FORMS = {'tv':'television', 'telly':'television', 'tvs':'televisions',
                'fridge':'refrigerator', 'fridges':'refrigerators',
                'ad':'advertisement', 'advert':'advertisement',
                'ads':'advertisements', 'adverts':'advertisements'}
_SPELLING_FORMS = {'colour':'color', 'colours':'colors', 'favourite':'favorite',
                   'favourites':'favorites', 'centre':'center', 'centres':'centers',
                   'theatre':'theater', 'theatres':'theaters', 'metre':'meter',
                   'metres':'meters', 'kilometre':'kilometer', 'kilometres':'kilometers'}
_CONTRACTIONS = {"don't":"do not", "doesn't":"does not", "didn't":"did not",
                 "isn't":"is not", "aren't":"are not", "wasn't":"was not",
                 "weren't":"were not", "can't":"cannot", "won't":"will not",
                 "couldn't":"could not", "wouldn't":"would not", "shouldn't":"should not",
                 "i'm":"i am", "we're":"we are", "you're":"you are", "they're":"they are"}
_EXPANDED_PAIRS = {tuple(form.split()):form for form in _CONTRACTIONS.values() if ' ' in form}
_EXPANDED_PAIRS.update({('can','not'):'cannot', ('t','v'):'television'})
RA_NUMBER_WORDS = _NUMBER_VALUES.keys() | _SCALES.keys() | {'hundred'}
_RA_LEXEMES = re.compile(r"(?<!\w)(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})(?![,\d\w])|[\w]+(?:['’][\w]+)*")

def ra_tokens(text):
    return _RA_LEXEMES.findall(text.casefold())

def _under_hundred(words, i):
    if i >= len(words):
        return None, i
    word = words[i]
    value = _NUMBER_VALUES.get(word)
    if value is None:
        return None, i
    end = i + 1
    if word in _TENS and end < len(words) and words[end] in _SMALL_NUMBERS[1:10]:
        return value + _NUMBER_VALUES[words[end]], end + 1
    return value, end

def _number_group(words, i):
    value, end = _under_hundred(words, i)
    digits = words[i].replace(',', '')
    if re.fullmatch(r'[1-9][0-9]{0,2}', digits):
        value, end = int(digits), i+1
    article = words[i:i+2] == ['a', 'hundred']
    if article:
        value, end = 1, i+1
    if value is not None and 1 <= value <= 9 and words[end:end+1] == ['hundred']:
        value *= 100
        end += 1
        rest = end + int(words[end:end+1] == ['and'])
        tail, next_end = _under_hundred(words, rest)
        if tail:
            return value + tail, next_end
    return value, end

def _cardinal(words, i):
    start = i
    total, limit, end = 0, float('inf'), i
    while i < len(words):
        value, after = _number_group(words, i)
        if value is None and words[i] == 'a' and i+1 < len(words) and words[i+1] in _SCALES:
            value, after = 1, i+1
        if value is None or (total and value == 0):
            break
        scale = _SCALES.get(words[after]) if after < len(words) else None
        if scale is None:
            return total + value, after
        if scale >= limit or value == 0 or value * scale >= limit:
            break
        total += value * scale
        limit, end = scale, after + 1
        i = end + int(words[end:end+1] == ['and'])
    return (total, end) if total else (None, start)

def _content_units(text):
    words = ra_tokens(text)
    units = []
    i = 0
    while i < len(words):
        start = i
        word = words[i]
        pair = _EXPANDED_PAIRS.get(tuple(words[i:i+2]))
        if pair is not None:
            key, i = pair, i+2
        else:
            value, end = _cardinal(words, i)
            if value is None:
                key = (_CONTRACTIONS.get(word.replace('’', "'")) or _SPELLING_FORMS.get(word)
                       or _SHORT_FORMS.get(word) or word.replace(',', ''))
                i += 1
            else:
                key, i = str(value), end
        units.append((key, words[start:i]))
    return units

def ra_content_equivalents(reference, response):
    """Use prompt tokens for matching cardinals and approved short forms."""
    a, b = _content_units(reference), _content_units(response)
    result = []
    for tag, i, j, k, l in SequenceMatcher(None, [u[0] for u in a], [u[0] for u in b], autojunk=False).get_opcodes():
        for _, original in (a[i:j] if tag == 'equal' else b[k:l]):
            result.extend(original)
    return result

def contains_answer(response, answer):
    """Match an answer as a complete word/phrase anywhere in a spoken response."""
    response_tokens=tokens(response)
    answer_tokens=tokens(answer)
    if not answer_tokens or len(answer_tokens)>len(response_tokens): return False
    return any(response_tokens[i:i+len(answer_tokens)]==answer_tokens
               for i in range(len(response_tokens)-len(answer_tokens)+1))

def alignment(reference,response,tokenize=tokens):
    a,b=tokenize(reference),tokenize(response)
    rows=[]; errors=0; matches=0
    # SequenceMatcher supplies ordered feedback; autojunk disabled for repeated words.
    for tag,i,j,k,l in SequenceMatcher(None,a,b,autojunk=False).get_opcodes():
        if tag=='equal':
            matches+=j-i
            rows.extend({'word':w,'status':'correct'} for w in a[i:j])
        else:
            errors+=max(j-i,l-k)
            rows.extend({'word':w,'status':'missed','color':'red'} for w in a[i:j])
            rows.extend({'word':w,'status':'extra','strikethrough':True} for w in b[k:l])
    # Exact edit distance for RA scoring, independent of display alignment.
    previous=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        current=[i]
        for j,y in enumerate(b,1): current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(x!=y)))
        previous=current
    return rows,previous[-1],matches


def repeat_sentence_content_points(reference, response):
    """Count prompt words in sequence for Pearson's published 0–3 bands."""
    expected=tokens(reference)
    heard=tokens(response)
    if not expected or not heard:
        return 0, 0
    # Pearson ignores material before and after a complete prompt response.
    if any(heard[i:i+len(expected)]==expected for i in range(len(heard)-len(expected)+1)):
        return 3, len(expected)
    previous=[0]*(len(heard)+1)
    for word in expected:
        current=[0]
        for j,spoken in enumerate(heard,1):
            current.append(previous[j-1]+1 if word==spoken else max(previous[j],current[-1]))
        previous=current
    matches=previous[-1]
    return (2 if matches*2>=len(expected) else 1) if matches else 0, matches

def form_score(t,text,practice_mode=True):
    n=len(tokens(text)); punct=bool(re.search(r'[.!?]',text)); allcaps=text.isupper()
    if t=='SWT':
        sentences=[s for s in re.split(r'[.!?]+(?:\s+|$)',text.strip()) if s.strip()]
        return int(n>=5 and (practice_mode or n<=75) and len(sentences)==1 and not allcaps)
    sentences=[s.strip() for s in re.split(r'[.!?]+',text) if s.strip()]
    lines=[line.strip() for line in text.splitlines() if line.strip()]
    bullet_only=bool(lines) and all(line.startswith(('-', '*','•')) for line in lines)
    very_short_only=bool(sentences) and all(len(tokens(s))<=4 for s in sentences)
    if allcaps or not punct or bullet_only or very_short_only: return 0
    if t=='WE':
        if practice_mode: return 2 if n>=200 else 1 if n>=120 else 0
        return 2 if 200<=n<=300 else 1 if 120<=n<=380 else 0
    return 2 if 50<=n<=70 else 1 if 40<=n<=100 else 0

def writing_form_issues(t,text):
    n=len(tokens(text))
    issues=[]
    if t=='SWT':
        sentences=[part for part in re.split(r'[.!?]+(?:\s+|$)',text.strip()) if part.strip()]
        if n<5: issues.append('write at least 5 words')
        if len(sentences)!=1: issues.append('write one complete sentence')
        if text.isupper(): issues.append('use normal capitalization')
    elif t=='WE':
        if n<120: issues.append('write at least 120 words')
        if text.isupper(): issues.append('use normal capitalization')
        if not re.search(r'[.!?]',text): issues.append('add sentence punctuation')
        lines=[line.strip() for line in text.splitlines() if line.strip()]
        if lines and all(line.startswith(('-', '*','•')) for line in lines): issues.append('write paragraphs instead of only bullet points')
        sentences=[part for part in re.split(r'[.!?]+',text) if part.strip()]
        if sentences and all(len(tokens(part))<=4 for part in sentences): issues.append('develop sentences beyond very short fragments')
    return issues


def score_question(q,assessor=None):
    assessor=assessor or OllamaAssessor(); t=q.type
    traits={}; details={}; feedback=[]; pending=[]; writing_edits=[]; writing_edit_source='unavailable'; method='normalized_read_aloud_practice_scale' if t=='RA' else 'answer_key'
    def trait(name,value,maximum): traits[name]={'score':value,'max':maximum}
    empty=not q.response or (isinstance(q.response,str) and not q.response.strip())
    sst_annotations=(_sst_annotation_pool.submit(writing_annotations,q.response,[],q.reference or q.prompt)
                     if t=='SST' and not q.skipped and not empty else None)
    maxima=RUBRICS.get(t,{'content':len(tokens(q.reference)),'pronunciation':5,'oral_fluency':5} if t=='RA' else {})
    if q.skipped or empty:
        if maxima:
            for name,m in maxima.items(): trait(name,0,m)
        else: trait('content',0,len(q.correct) if isinstance(q.correct,list) and t not in {'ASQ','RO'} else len(q.correct)-1 if t=='RO' else len(tokens(q.reference)) if t=='WFD' else 1)
        feedback=['Question skipped or no response provided.']
    elif t in {'MCM_R','MCM_L','HIW'}:
        good=set(q.response)&set(q.correct); bad=set(q.response)-set(q.correct)
        trait('content',max(0,len(good)-len(bad)),len(q.correct))
        details={'correct_selected':sorted(good),'incorrect_selected':sorted(bad),'missed':sorted(set(q.correct)-set(q.response)),'penalty':len(bad)}
        if bad: feedback.append('Incorrect selections: '+', '.join(sorted(bad))+'. Remove these; each incorrect choice reduces your points.')
        if details['missed']: feedback.append('Missing correct selections: '+', '.join(sorted(details['missed']))+'. Review the passage/audio for these choices.')
    elif t in {'MCS_R','MCS_L','HCS','SMW','ASQ'}:
        keys=q.correct if isinstance(q.correct,list) else [q.correct]
        if t=='ASQ':
            matched=[answer for answer in keys if contains_answer(q.response,answer)]
            if matched:
                # A clear answer-key hit always earns the point, even if the
                # learner repeats other guesses before or after it.
                trait('vocabulary',1,1)
                details={'matched_answers':matched,'match_source':'answer_key_phrase',
                         'match_rule':'complete answer word or phrase may appear anywhere in the spoken response'}
            else:
                # ASR may render an equivalent spoken answer differently (for
                # example, "seven" for an answer key of "7"). Ask the assessor
                # to judge equivalence, but keep exact key matching as the
                # deterministic path and never let a model failure break scoring.
                try:
                    assessment=assessor.assess(q,{'vocabulary':1})
                    ai_score=assessment['traits']['vocabulary']
                    trait('vocabulary',ai_score,1)
                    feedback.extend(assessment.get('feedback',[]))
                    details={'matched_answers':[],'match_source':'ai_semantic_answer_check',
                             'ai_feedback':assessment.get('feedback',[])}
                except AssessmentUnavailable:
                    trait('vocabulary',0,1)
                    details={'matched_answers':[],'match_source':'answer_key_phrase_no_ai_match',
                             'match_rule':'complete answer word or phrase may appear anywhere in the spoken response'}
                    feedback.append('The accepted answer was not detected. State the answer clearly; extra guesses do not earn credit by themselves.')
            if t=='ASQ' and traits.get('vocabulary',{}).get('score')==1 and not feedback:
                feedback.append('Correct answer detected. Give the answer clearly and avoid adding conflicting guesses.')
        else:
            is_correct=q.response in keys
            trait('content',int(is_correct),1)
            if not is_correct:
                feedback.append('Your selected answer does not match the answer key. Recheck the evidence in the passage or audio before choosing.')
    elif t in {'FIB','FIB_DD','FIB_L'}:
        details['blanks']=[{'index':i,'expected':w,'actual':q.response[i] if i<len(q.response) else '',
            'correct':i<len(q.response) and w.strip().casefold()==q.response[i].strip().casefold()} for i,w in enumerate(q.correct)]
        trait('content',sum(x['correct'] for x in details['blanks']),len(q.correct))
        wrong=[x for x in details['blanks'] if not x['correct']]
        if wrong: feedback.append('Review blank(s) '+', '.join(str(x['index']+1) for x in wrong)+': expected '+', '.join(x['expected'] for x in wrong)+'.')
    elif t=='RO':
        pairs=set(zip(q.correct,q.correct[1:])); actual=list(zip(q.response,q.response[1:]))
        details['pairs']=[{'pair':list(p),'correct':p in pairs} for p in actual]
        trait('content',sum(p in pairs for p in actual),len(q.correct)-1)
        wrong=[x['pair'] for x in details['pairs'] if not x['correct']]
        if wrong:
            details['expected_order']=q.correct
            feedback.append('These adjacent links do not match the answer key: '+ '; '.join(' → '.join(pair) for pair in wrong)+'. Compare transition words and references, then reorder the paragraphs.')
    elif t=='WFD':
        remaining=Counter(tokens(q.reference)); rows=[]; score=0
        for w in tokens(q.response):
            correct=remaining[w]>0
            if correct: remaining[w]-=1; score+=1
            rows.append({'word':w,'status':'correct' if correct else 'extra','strikethrough':not correct})
        rows.extend({'word':w,'status':'missed','color':'red'} for w,n in remaining.items() for _ in range(n))
        details['words']=rows; trait('content',score,len(tokens(q.reference)))
        missing=[row['word'] for row in rows if row['status']=='missed']
        extra=[row['word'] for row in rows if row['status']=='extra']
        if missing: feedback.append('Words omitted or misrecognized: '+', '.join(missing)+'. Check the recording and include each missing word.')
        if extra: feedback.append('Extra or repeated words: '+', '.join(extra)+'. Remove these and preserve the original sentence wording.')
    else:
        method='published_item_rubric_with_local_ai_estimates'
        if t=='RA': method='normalized_read_aloud_practice_scale'
        if t in {'RA','RS'}:
            comparison=' '.join(ra_content_equivalents(q.reference,q.response)) if t=='RA' else q.response
            tokenize = ra_tokens if t=='RA' else tokens
            rows,errors,matches=alignment(q.reference,comparison,tokenize)
            details={'words':rows,'reference_word_count':len(tokenize(q.reference)),'response_word_count':len(tokenize(q.response)),'edit_errors':errors}
            if t=='RA':
                prompt_words=details['reference_word_count']
                credited_words=max(0,prompt_words-errors)
                content_score=round(5*credited_words/prompt_words,2) if prompt_words else 0
                trait('content',content_score,maxima['content'])
                details.update({'content_credited_words':credited_words,'content_raw_max':prompt_words,
                                'content_scale':'proportional_0_to_5_practice_score'})
            else:
                official_band,ordered_matches=repeat_sentence_content_points(q.reference,q.response)
                content_points=round(3*ordered_matches/len(tokens(q.reference)),2)
                trait('content',content_points,3)
                details['ordered_match_count']=ordered_matches
                details['content_rule']='proportional practice score: 3 × ordered prompt words matched ÷ prompt word count'
                details['published_rubric_band']=official_band
            missed=[x['word'] for x in rows if x['status']=='missed']
            extra=[x['word'] for x in rows if x['status']=='extra']
            if missed: feedback.append('Words missed: '+', '.join(missed)+'. Practice the full sentence and keep these words in sequence.')
            if extra: feedback.append('Added or substituted words: '+', '.join(extra)+'. Match the prompt wording more closely.')
        if 'form' in maxima:
            practice_form=form_score(t,q.response)
            trait('form',practice_form,maxima['form'])
            details['word_count']=len(tokens(q.response))
            if t in {'SWT','WE'}:
                official_form=form_score(t,q.response,False)
                if practice_form!=official_form:
                    details['official_form_score']=official_form
                    details['form_practice_upper_limit_removed']=True
                    details['form_note']='Practice scoring has no upper word limit. Pearson form points would be lower at this length.'
                    method='practice_form_without_upper_limit_with_local_ai_estimates'
        needed={k:m for k,m in maxima.items() if k not in traits and k not in {'pronunciation','oral_fluency'}}
        if traits.get('form',{}).get('score')==0:
            feedback.append('Your answer does not meet this question’s format requirements. Check its length and structure, then try again.')
            if t in {'SWT','WE'}:
                feedback.append('Word count: '+str(len(tokens(q.response)))+'. To meet form: '+'; '.join(writing_form_issues(t,q.response))+'.')
            elif t=='SST':
                feedback.append('Current word count: '+str(len(tokens(q.response)))+'. Follow the required word range, sentence count, and punctuation.')
            for k,m in maxima.items(): trait(k,0,m)
            if t in {'SWT','WE'}:
                details['ai_assessment_status']='unavailable'
                try:
                    diagnostic=assessor.assess(q,{k:m for k,m in maxima.items() if k!='form'})
                    details['ai_assessment_status']='diagnostic_only'
                    feedback.extend(verified_writing_feedback(diagnostic.get('feedback',[]),q.response))
                    writing_edits,writing_edit_source=writing_annotations(q.response,diagnostic.get('writing_edits',[]))
                except AssessmentUnavailable as e:
                    details['assessment_error']=str(e)
                    feedback.append('AI writing review unavailable: '+str(e))
                    writing_edits,writing_edit_source=writing_annotations(q.response,[])
        else:
            if needed:
                try:
                    requested={**needed,'relevance':2} if t=='RL' and 'content' in needed else needed
                    assessment=assessor.assess(q,requested)
                    for k,m in needed.items():
                        v=assessment['traits'][k]
                        if type(v) is not int or not 0<=v<=m: raise AssessmentUnavailable('Invalid trait score')
                        if t=='RL' and k=='content':
                            relevance=assessment['traits'].get('relevance')
                            if type(relevance) is not int or not 0<=relevance<=2:
                                raise AssessmentUnavailable('Invalid lecture relevance assessment')
                            details['lecture_relevance']={'score':relevance,'max':2}
                            if relevance==0:
                                shared=rl_shared_elements(q.reference or q.prompt,q.response)
                                v=4 if shared>=3 else 2 if shared else 0
                                if v:
                                    details['lecture_relevance']['score']=1
                                    details['content_adjustment']='lecture-specific terms recovered from a noisy transcript'
                                    assessment['feedback']=['The response includes lecture-specific terms, but the recognized words do not clearly explain the lecture’s central argument.']
                            elif relevance==1:
                                if v>=3:
                                    v=5
                                    details['content_adjustment']='AI identified a correctly explained lecture point despite a partial relevance rating'
                                else:
                                    v=max(v,4 if rl_shared_elements(q.reference or q.prompt,q.response)>=3 else 2)
                                    details['content_adjustment']='lecture-specific terms credited in a partial retelling'
                            else:
                                if v<5:
                                    v=5
                                    details['content_adjustment']='AI confirmed a relevant central idea expressed in the learner’s own words'
                                if v==5 and rl_complete_coverage(q.reference or q.prompt,q.response):
                                    v=6
                                    details['content_adjustment']='central ideas confirmed across the lecture'
                                    assessment['feedback']=['The retelling accurately covers the lecture’s central ideas and relationships.']
                            details['content_before_ease']=v
                            details['content_ease_multiplier']=1.1
                            v=round(min(m,v*1.1),2)
                        if t=='SGD' and k=='content':
                            details['content_before_ease']=v
                            details['content_ease_multiplier']=1.1
                            v=round(min(m,v*1.1),2)
                        if t=='DI' and k=='content':
                            cap=di_content_cap(q.prompt or q.reference,q.response)
                            if cap is not None and v>cap:
                                v=cap
                                details['content_cap']='generic chart template with no image fact' if cap==0 else 'brief chart response without a value or comparison'
                                assessment['feedback'].append('Add a supported value, trend, or comparison from the image; a chart introduction alone does not describe its main features.')
                            if cap is None and 1<=v<=4 and di_supported_detail(q.prompt or q.reference,q.response):
                                v=min(5,v+2 if v<=3 else v+1)
                                details['content_partial_credit']='supported chart detail credited'
                            if v in {4,5} and cap is None and di_chart_coverage(q.prompt or q.reference,q.response):
                                v=6
                                details['content_adjustment']='key chart values and comparison confirmed in the response'
                                assessment['feedback']=['The response covers the chart’s key values and comparison.']
                        trait(k,v,m)
                    if t in {'SWT','WE'}:
                        details['ai_assessment_status']='completed'
                        writing_edits,writing_edit_source=writing_annotations(q.response,assessment.get('writing_edits',[]))
                    feedback.extend(verified_writing_feedback(assessment['feedback'],q.response) if t in {'SWT','WE'}
                                    else verified_sst_feedback(assessment['feedback'],q.response,traits['content']['score']) if t=='SST'
                                    else assessment['feedback'])
                except AssessmentUnavailable as e:
                    details['assessment_error']=str(e)
                    if t in {'SWT','WE'}:
                        details['ai_assessment_status']='unavailable'
                        writing_edits,writing_edit_source=writing_annotations(q.response,[])
                    pending.extend(needed); feedback.append(str(e))
            if t in SPOKEN:
                for name in ('pronunciation','oral_fluency'):
                    if q.speech: trait(name,getattr(q.speech,name),5)
                    else: pending.append(name)
                if q.speech:
                    details['speech_source']=q.speech.source
                    details['pronunciation_words']=[{'word':w.word,'score':w.pronunciation,'color':'green' if w.pronunciation>=80 else 'yellow' if w.pronunciation>=50 else 'red','pause_after': '/' if w.pause_after_seconds>=0.5 else '', 'pause_seconds':w.pause_after_seconds} for w in q.speech.words]
                else: feedback.append('Audio pronunciation and fluency evidence required; transcript accuracy is not pronunciation.')
            if traits.get('content',{}).get('score')==0:
                for k,m in maxima.items(): trait(k,0,m)
                pending=[]; feedback.append('Your answer does not yet cover the question’s key content. Review the prompt and add the relevant ideas or words.')
    maximum=sum(x['max'] for x in traits.values())
    total=sum(x['score'] for x in traits.values())
    correctness=round(100*total/maximum,4) if maximum and not pending else None
    result={'id':q.id,'type':t,'section':SECTIONS[t],'status':'pending' if pending else 'scored',
       'method':method,'score':round(total,4) if not pending else None,'max_score':sum(maxima.values()) if maxima else maximum,
       'correctness':correctness,'traits':traits,'pending_traits':pending,'details':details,
       'feedback':learner_feedback(feedback,t),'response':q.response}
    if t in {'SWT','WE','SST'}:
        result['writing']={'response':q.response,'word_count':len(tokens(q.response)),
            'guidance':'Write one sentence of at least 5 words; this practice score has no upper word limit.' if t=='SWT' else 'Write an essay of at least 120 words; full practice form points begin at 200 words, with no upper word limit.' if t=='WE' else 'Write a summary of 50–70 words.',
            'trait_maxima':maxima,'score_kind':'practice_estimate_using_published_rubric',
            'limitation':'Raw trait points follow Pearson’s published task rubric. This local AI estimate is not a calibrated Pearson score.'}
        if t=='SST':
            if sst_annotations is not None:
                try:
                    writing_edits,writing_edit_source=sst_annotations.result(timeout=20)
                except FutureTimeout:
                    writing_edits,writing_edit_source=[],'timeout'
                except Exception:
                    writing_edits,writing_edit_source=[],'unavailable'
            result['writing']['edits']=writing_edits
            result['writing']['annotation_source']=writing_edit_source
            result['writing']['improvement_tips']=improvement_tips(t,traits,writing_edits) if not pending and traits.get('form',{}).get('score',0)>0 else None
        elif t in {'SWT','WE'}:
            result['writing']['edits']=writing_edits
            result['writing']['annotation_source']=writing_edit_source
            result['writing']['improvement_tips']=improvement_tips(t,traits,writing_edits) if not pending and traits.get('form',{}).get('score',0)>0 else None
    return result

def build_report(attempt,assessor=None,weights=None):
    results=[score_question(q,assessor) for q in attempt.questions]
    groups={t:[r for r in results if r['type']==t] for t in TARGETS}
    reports={}
    for module,table in (weights or WEIGHTS).items():
        rows=[]; numerator=0; coverage=0; partial=0; partial_weight=0
        for t,weight in table.items():
            items=groups[t]; finished=[r for r in items if r['status']=='scored']
            complete=bool(items) and len(finished)==len(items)
            pct=sum(r['correctness'] for r in finished)/len(finished) if finished else None
            target=attempt.targets.get(t,TARGETS[t])
            if complete: numerator+=pct*weight; coverage+=weight
            if pct is not None: partial+=pct*weight; partial_weight+=weight
            rows.append({'section':SECTIONS[t],'item':t,'contribute':weight,'my_correctness':round(pct,2) if complete else None,
                'target':target,'status':('Good' if pct>=target else 'Bad') if complete else 'Pending' if items else 'Not attempted',
                'question_count':len(items),'scored_count':len(finished)})
        complete=abs(coverage-sum(table.values()))<1e-8
        pct=numerator/sum(table.values()) if complete else None
        reports[module]={'rows':rows,'complete':complete,'weight_total':sum(table.values()),
           'coverage_percent':round(100*coverage/sum(table.values()),2),
           'correctness':round(pct,2) if pct is not None else None,
           'partial_correctness':round(partial/partial_weight,2) if partial_weight else None}
    return {'attempt_id':attempt.attempt_id,'score_kind':'practice_weighted_correctness_not_pearson_score',
       'report':reports,'questions':results,'assumptions':[
       'Module and overall weights come from the supplied deck, not Pearson’s scoring engine. Reading totals 101%; normalized by its weight total.',
       'Overall is calculated independently from question-type weights, never averaged from modules.',
       'Three <1% overall weights use 0.5%. Overall weights are normalized; these are approximate.',
       'No 10–90 score is derived: Pearson’s calibrated reporting model is proprietary and cannot be reconstructed from a local rubric.',
       'Type correctness averages per-question percentages. Missing types and pending assessments prevent a complete score.',
       'Speech evidence must come from a trusted acoustic assessor, not the learner client.']}
