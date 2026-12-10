"""Typed evidence checks on reader proposals; admissibility is not verification.

Conservative English-language guards. They do not certify population identity,
independence or whether a binomial model is scientifically appropriate.
"""
import math
import re
from engine.ai.lector_multimodal import FIELDS, validate_proposal


def review_spec(claim,proposal,sources):
    issues=validate_proposal(proposal,sources)
    if not isinstance(proposal,dict):return {'admissible_for_review':False,'issues':issues,'changes_verdict':False}
    for name in FIELDS:
        field=proposal.get(name)
        if not isinstance(field,dict):continue
        value=field.get('value');quote=field.get('quote','')
        if value is None:
            issues.append(name+':missing');continue
        if not isinstance(quote,str):continue
        if name in ('successes','trials') and isinstance(value,(int,float)):
            matches=list(re.finditer(r'(?<![\w.])(?:\d+(?:\.\d+)?|\.\d+)\s*%?',quote))
            # An integer-looking percentage is still a percentage, not a count.
            if not any(not m.group().strip().endswith('%') and math.isclose(float(m.group()),value,abs_tol=1e-12,rel_tol=0) for m in matches):
                issues.append(name+':no_explicit_integer_count')
        if name=='null_probability':
            if not re.search(r'\b(?:null (?:hypothesis|probability)|H\s*0|hypothesized probability)\b',quote,re.I):
                issues.append(name+':no_explicit_null_statement')
            if re.search(r'\b(?:not (?:given|stated|specified|described)|unspecified|unknown)\b',quote,re.I):
                issues.append(name+':null_is_unspecified')
        if name=='alternative':
            alternatives={'greater':r'\b(?:alternative.{0,20}greater|greater alternative)\b',
                          'less':r'\b(?:alternative.{0,20}less|less alternative)\b',
                          'two-sided':r'\btwo[- ](?:sided|tailed)\b'}
            if value not in alternatives or not re.search(alternatives[value],quote,re.I):
                issues.append(name+':direction_not_explicit')
        # Reject clear population switches; passing this bounded lexical guard
        # does not establish that two differently worded populations are equal.
        patients=lambda s:bool(re.search(r'\bpatients?\b',s,re.I))
        controls=lambda s:bool(re.search(r'\bcontrols?\b',s,re.I))
        if patients(claim) and not controls(claim) and controls(quote) and not patients(quote):
            issues.append(name+':different_population')
        if controls(claim) and not patients(claim) and patients(quote) and not controls(quote):
            issues.append(name+':different_population')
    return {'admissible_for_review':not issues,'issues':list(dict.fromkeys(issues)),
            'changes_verdict':False,
            'scope':'Precondition checks only. Review population, estimand, independence and original method before any real-study execution.'}
