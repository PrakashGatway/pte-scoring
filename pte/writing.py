"""Validate writing annotations against the learner's exact submitted text."""
import re
import threading


_language_tool = None
_language_tool_lock = threading.Lock()


def verified_writing_feedback(feedback, response):
    """Discard literal omission claims contradicted by words in the answer."""
    response_words=set(re.findall(r"[\w]+(?:['’][\w]+)*", response.casefold()))
    stopwords={'a','an','and','about','by','for','in','is','of','on','or','the','to','with',
               'mention','mentions','response','answer','summary','essay'}
    kept=[]
    for item in feedback:
        if not isinstance(item,str):
            continue
        claim=re.search(r'\b(?:omits?|lacks?|missing|does not (?:mention|include)|fails to (?:mention|include))\b([^.!?;]*)',item,re.I)
        if claim:
            claimed=[word for word in re.findall(r"[\w]+(?:['’][\w]+)*",claim.group(1).casefold()) if word not in stopwords]
            if len(claimed)>=2 and all(word in response_words for word in claimed):
                continue
        kept.append(item)
    return kept


def verified_sst_feedback(feedback, response, content_score):
    """Reject an omission claim when the alleged detail is in the summary."""
    response_words=set(re.findall(r"[\w]+(?:['’][\w]+)*",response.casefold()))
    common={'a','an','and','are','as','by','for','from','how','in','is','it','of','on',
            'or','that','the','their','this','to','with','response','summary','lecture',
            'specific','benefit','benefits','idea','ideas','fact','facts','need','needs'}
    kept=[]
    for item in feedback:
        if not isinstance(item,str):
            continue
        claim=re.search(r'\b(?:omits?|lacks?|missing|does not mention|fails to mention)\b([^.!?;]*)',item,re.I)
        if claim:
            claimed=[word for word in re.findall(r"[\w]+(?:['’][\w]+)*",claim.group(1).casefold())
                     if word not in common]
            shared=sum(word in response_words for word in claimed)
            if len(claimed)>=2 and shared>=2 and shared/len(claimed)>=0.5:
                continue
        kept.append(item)
    if kept:
        return kept
    if content_score==0:
        return ['The response does not clearly summarize the lecture; state its central message and a supporting relationship.']
    if content_score<4:
        return ['The summary is relevant; compare it with the lecture and state the main ideas and their relationships more precisely.']
    return ['The summary covers the lecture’s central ideas; keep the wording accurate and concise.']


def verified_edits(response, suggestions):
    if not isinstance(suggestions, list):
        return []
    accepted = []
    occupied = []
    for item in suggestions[:20]:
        if not isinstance(item, dict):
            continue
        kind = item.get('kind')
        category = item.get('category')
        original = item.get('original')
        replacement = item.get('replacement')
        explanation = item.get('explanation')
        if (kind not in {'substitute', 'delete', 'insert'} or category not in {'grammar', 'spelling', 'word_choice'}
                or not all(isinstance(value, str) for value in (original, replacement, explanation))
                or not original.strip() or len(original) > 60 or len(replacement) > 80
                or not explanation.strip() or len(explanation) > 350):
            continue
        if kind == 'insert' and (len(original.split()) > 2 or len(replacement.split()) > 5):
            continue
        if kind == 'substitute' and (len(original.split()) > 8 or len(replacement.split()) > 8):
            continue
        if kind == 'delete' and len(original.split()) > 5:
            continue
        if kind == 'delete' and replacement.strip():
            continue
        if kind != 'delete' and (not replacement.strip() or replacement.strip().casefold() == original.strip().casefold()):
            continue
        # Only annotate complete, exact phrases. A model-generated correction must
        # never be displayed over unrelated text or over another correction.
        pattern = re.compile(r'(?<!\w)' + re.escape(original) + r'(?!\w)')
        for match in pattern.finditer(response):
            start, end = match.span()
            if any(start < previous_end and end > previous_start for previous_start, previous_end in occupied):
                continue
            accepted.append({'kind': kind, 'category': category, 'original': response[start:end],
                             'replacement': replacement, 'explanation': explanation,
                             'start': start, 'end': end})
            occupied.append((start, end))
            break
    return sorted(accepted, key=lambda edit: edit['start'])


def local_language_edits(response):
    """Return offset-backed grammar/spelling corrections from local LanguageTool."""
    global _language_tool
    try:
        import language_tool_python
        with _language_tool_lock:
            if _language_tool is None:
                _language_tool = language_tool_python.LanguageTool('en-US', language_tool_download_version='6.8')
            matches = _language_tool.check(response)
    except Exception:
        return [], 'unavailable'
    edits = []
    occupied = []
    for match in matches:
        start, end = match.offset, match.offset + match.error_length
        if not 0 <= start <= end <= len(response) or not match.replacements:
            continue
        insertion = start == end
        if insertion:
            anchor = re.search(r'\b[\w’\x27]+\b\W*$', response[:start])
            if not anchor:
                continue
            start, end = anchor.start(), anchor.end()
        if any(start < old_end and end > old_start for old_start, old_end in occupied):
            continue
        issue_type = str(match.rule_issue_type).lower()
        if issue_type in {'style', 'locale-violation'}:
            continue
        original = response[start:end]
        replacement = str(match.replacements[0])
        if issue_type == 'misspelling' and re.match(r'\s+for\b',response[end:],re.I):
            suitable=next((candidate for candidate in match.replacements
                           if str(candidate).casefold()=='suitable'),None)
            if suitable is not None:
                replacement='suitable'
        if replacement.casefold() == original.casefold() or len(replacement) > 120:
            continue
        category = 'spelling' if issue_type == 'misspelling' else 'grammar'
        kind = 'insert' if insertion else 'delete' if not replacement else 'substitute'
        edits.append({'kind': kind, 'category': category, 'original': original,
                      'replacement': replacement, 'explanation': str(match.message)[:350],
                      'start': start, 'end': end})
        occupied.append((start, end))
    return edits[:60], 'local_languagetool'


def local_grammar_edits(response):
    """Mark a few high-confidence agreement and article errors missed by LanguageTool."""
    edits=[]
    def add(start, end, replacement, explanation):
        original=response[start:end]
        if original == replacement or any(start < edit['end'] and end > edit['start'] for edit in edits):
            return
        edits.append({'kind':'substitute','category':'grammar','original':original,
                      'replacement':replacement,'explanation':explanation,
                      'start':start,'end':end})

    verb_forms={'save':'saves','meet':'meets','make':'makes','help':'helps','show':'shows',
                'need':'needs','provide':'provides','give':'gives','take':'takes',
                'use':'uses','seem':'seems','work':'works','do':'does','have':'has','go':'goes'}
    verbs='|'.join(verb_forms)
    for match in re.finditer(r'\bdiscussing about\b',response,re.I):
        add(*match.span(),match.group(0).split()[0],
            'Use “discuss” directly without “about”.')
    for match in re.finditer(r'\b(?:it|he|she)\s+(?:(?:also|often|usually|always|sometimes)\s+)?(?P<verb>'+verbs+r')\b',response,re.I):
        before=re.findall(r'\b\w+\b',response[max(0,match.start()-12):match.start()].lower())
        if before and before[-1] in {'let','make','help','watch','hear','see','feel'}:
            continue
        verb=match.group('verb')
        replacement=verb_forms[verb.lower()]
        if verb[0].isupper(): replacement=replacement.capitalize()
        add(*match.span('verb'),replacement,'Use the third-person singular verb with this subject.')

    for match in re.finditer(r'\b(?P<article>a)\s+same\b',response,re.I):
        add(*match.span('article'),'The' if match.group('article')[0].isupper() else 'the',
            'Use “the same” for this fixed expression.')

    plural={'planner':'planners','meeting':'meetings','student':'students','teacher':'teachers',
            'question':'questions','service':'services','platform':'platforms',
            'company':'companies','country':'countries','person':'people'}
    for match in re.finditer(
        r'\b(?:all|many|several|both|these|those)\s+(?:(?:business|online|other|different|new)\s+)?'
        r'(?P<noun>planner|meeting|student|teacher|question|service|platform|company|country|person)\b',
        response,re.I):
        noun=match.group('noun')
        add(*match.span('noun'),plural[noun.lower()],
            'This quantifier requires a plural count noun.')

    for match in re.finditer(r'\b(?:business|online|group|virtual)\s+(?P<noun>meeting)\s+(?:are|were|have)\b',response,re.I):
        before=re.findall(r'\b\w+\b',response[max(0,match.start()-12):match.start()].lower())
        if before and before[-1] in {'the','a','an','this','that'}:
            continue
        add(*match.span('noun'),'meetings','Use a plural noun with the plural verb.')

    for match in re.finditer(r'\b(?:on|in)\s+online\s+(?:platform|meeting|class|forum|service)\b',response,re.I):
        words=match.group(0).split()
        add(*match.span(),words[0]+' an '+' '.join(words[1:]),
            'A singular count noun needs an article here.')
    return sorted(edits,key=lambda edit:edit['start'])[:60]


def _one_edit_apart(word, candidate):
    if abs(len(word)-len(candidate))>1 or word==candidate:
        return False
    if len(word)==len(candidate):
        different=[i for i,(left,right) in enumerate(zip(word,candidate)) if left!=right]
        return len(different)==1 or (len(different)==2 and different[1]==different[0]+1
               and word[different[0]]==candidate[different[1]]
               and word[different[1]]==candidate[different[0]])
    short,long=sorted((word,candidate),key=len)
    return any(short==long[:i]+long[i+1:] for i in range(len(long)))


def source_spelling_edits(response, reference):
    """Use the lecture vocabulary only when LanguageTool confirms a misspelling."""
    if not reference or _language_tool is None:
        return []
    source_words={word.casefold() for word in re.findall(r'\b[A-Za-z]{4,}\b',reference)}
    edits=[]; checked={}
    for match in re.finditer(r'\b[A-Za-z]{4,}\b',response):
        word=match.group(0)
        if word.casefold() in source_words:
            continue
        candidates=[candidate for candidate in source_words if _one_edit_apart(word.casefold(),candidate)]
        if len(candidates)!=1:
            continue
        candidate=candidates[0]
        if word.casefold() not in checked:
            try:
                with _language_tool_lock:
                    matches=_language_tool.check(word)
                checked[word.casefold()]={str(suggestion).casefold() for issue in matches
                                         if str(issue.rule_issue_type).lower()=='misspelling'
                                         for suggestion in issue.replacements}
            except Exception:
                checked[word.casefold()]=set()
        if candidate not in checked[word.casefold()]:
            continue
        edits.append({'kind':'substitute','category':'spelling','original':word,
                      'replacement':candidate.capitalize() if word[0].isupper() else candidate,
                      'explanation':'The lecture uses this spelling, and the local spellchecker confirms the submitted word is misspelled.',
                      'start':match.start(),'end':match.end()})
    return edits[:60]


def combine_edits(language_edits, model_edits):
    result = list(language_edits)
    for edit in model_edits:
        if not any(edit['start'] < other['end'] and edit['end'] > other['start'] for other in result):
            result.append(edit)
    return sorted(result, key=lambda edit: edit['start'])


def writing_annotations(response, suggestions, reference=''):
    language_edits, language_status=local_language_edits(response)
    source_edits=source_spelling_edits(response,reference)
    rule_edits=local_grammar_edits(response)
    model_edits=verified_edits(response,suggestions)
    combined=combine_edits(combine_edits(combine_edits(source_edits,rule_edits),language_edits),model_edits)
    sources=[]
    for name, candidates in (('source_verified_spelling',source_edits),('local_languagetool',language_edits),
                             ('local_grammar_rules',rule_edits),('local_ai',model_edits)):
        if any(edit is candidate for edit in combined for candidate in candidates):
            sources.append(name)
    return combined, '_and_'.join(sources) if sources else 'none_found' if language_status!='unavailable' else 'unavailable'


def improvement_tips(question_type, traits, edits):
    vocabulary = traits.get('vocabulary_range') or traits.get('vocabulary') or {}
    content = traits.get('content') or {}
    development = traits.get('development_structure_coherence') or {}
    argument_parts = [trait for trait in (content, development) if trait.get('max')]
    argument_quality = round(100 * sum(trait['score'] / trait['max'] for trait in argument_parts) / len(argument_parts)) if argument_parts else None
    return {
        'vocabulary_range_percent': round(100 * vocabulary['score'] / vocabulary['max']) if vocabulary.get('max') else None,
        'grammar_issues_marked': sum(edit['category'] == 'grammar' for edit in edits),
        'spelling_issues_marked': sum(edit['category'] == 'spelling' for edit in edits),
        'argument_quality_percent': argument_quality,
        'argument_label': 'Argument quality' if question_type == 'WE' else 'Main idea coverage',
        'counts_are_partial': True,
    }
