"""Small Gemini REST client. Credentials exist only in environment/memory.

No search tools, URL context or automatic model substitution. Retries are bounded.
Usage estimates use published standard token rates, not the account's invoice.
"""
from __future__ import annotations
import hashlib
import json
import os
import re
import random
import time
import urllib.error
import urllib.request

DEFAULT_MODEL = "gemini-3-flash-preview"
RATES = {"gemini-3-flash-preview": (.5, 3.0), "gemini-3.1-pro-preview": (2.0, 12.0),
         "gemini-2.5-flash": (.3, 2.5), "gemini-4-carbon": (4.0, 20.0)}


class GeminiError(RuntimeError):
    def __init__(self, code, detail=""):
        self.code = code
        super().__init__(f"Gemini {code}" + (f": {detail}" if detail else ""))


class GeminiClient:
    def __init__(self, model=None, *, max_calls=12, max_estimated_usd=1.0, max_output_tokens=3072, timeout=90, max_retries=0):
        self._key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not self._key:
            raise GeminiError("missing_key", "Define GEMINI_API_KEY en el entorno; no en el código.")
        self.model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
        if not re.fullmatch(r"[a-zA-Z0-9._-]+", self.model) or self.model not in RATES:
            raise GeminiError("unsupported_model", "Selecciona un modelo con tarifa registrada en RATES.")
        if max_calls < 1 or not 128 <= max_output_tokens <= 8192 or max_estimated_usd <= 0:
            raise ValueError("Invalid call/token/cost limits")
        self.max_calls, self.max_estimated_usd = max_calls, max_estimated_usd
        self.max_output_tokens, self.timeout = max_output_tokens, timeout
        if not 0 <= max_retries <= 3:
            raise ValueError('max_retries must be between 0 and 3')
        self.max_retries = max_retries
        self.retry_events = []
        self.usage_incomplete = False
        self.calls = 0
        self.estimated_cost_usd = 0.0
        self.tokens = {"prompt":0, "output":0, "thinking":0}
        self.model_versions = set()
        self.stopped = None

    def summary(self):
        return {"provider":"Google Gemini API", "model_requested":self.model,
                "model_versions":sorted(self.model_versions), "requests_attempted":self.calls,
                "tokens":dict(self.tokens), "estimated_standard_cost_usd":round(self.estimated_cost_usd,8),
                "actual_billed_usd":None, "cost_note":"Standard token-rate estimate, including thinking; account free tier/discounts/invoice unknown.",
                "pricing_source":"https://ai.google.dev/gemini-api/docs/pricing", "pricing_checked":"2026-12-08",
                "max_calls":self.max_calls, "max_estimated_usd":self.max_estimated_usd,
                "stop_reason":self.stopped, "web_search":False, "max_retries":self.max_retries,
                "retry_events":list(self.retry_events), "usage_incomplete":self.usage_incomplete}

    def generate(self, system, context, schema):
        if self.stopped:
            raise GeminiError(self.stopped)
        payload={"systemInstruction":{"parts":[{"text":system}]},
                 "contents":[{"role":"user", "parts":[{"text":json.dumps(context,ensure_ascii=False)}]}],
                 "generationConfig":{"temperature":0, "maxOutputTokens":self.max_output_tokens,
                                     "responseMimeType":"application/json", "responseSchema":schema}}
        if self.model.startswith("gemini-3"):
            payload["generationConfig"]["thinkingConfig"]={"thinkingLevel":"low"}
        elif self.model.startswith("gemini-2.5"):
            payload["generationConfig"]["thinkingConfig"]={"thinkingBudget":512}
        body=json.dumps(payload,ensure_ascii=False).encode("utf-8")
        if len(body)>64_000:
            raise GeminiError("context_limit", "El contexto excede el límite local de 64 KB.")
        rate_in,rate_out=RATES[self.model]
        # UTF-8 bytes conservatively bound text tokens; reserve the full output limit.
        reserve=(len(body)*rate_in+self.max_output_tokens*rate_out)/1e6
        if self.calls>=self.max_calls or self.estimated_cost_usd+reserve>self.max_estimated_usd:
            self.stopped="budget_limit"
            raise GeminiError(self.stopped)
        request=urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            data=body,headers={"Content-Type":"application/json","x-goog-api-key":self._key})
        started=time.monotonic()
        for attempt in range(self.max_retries + 1):
            self.calls+=1
            try:
                with urllib.request.urlopen(request,timeout=self.timeout) as response:
                    raw=json.load(response)
                break
            except urllib.error.HTTPError as exc:
                # Never persist the server body, headers, or authentication values.
                transient=exc.code in (408,429,500,502,503,504)
                if exc.code != 429:
                    self.usage_incomplete=True
                if transient and attempt < self.max_retries and self.calls < self.max_calls:
                    delay=min(10.0,2**attempt+random.uniform(0,.25))
                    try:
                        retry_after=float(exc.headers.get('Retry-After','0'))
                        delay=min(10.0,max(delay,retry_after))
                    except (ValueError,TypeError,AttributeError):
                        pass
                    exc.close()
                    self.retry_events.append({'http_status':exc.code,'delay_seconds':round(delay,3),'after_request':self.calls})
                    time.sleep(delay)
                    continue
                self.stopped=f"http_{exc.code}"
                exc.close()
                raise GeminiError(self.stopped, "Reintentos acotados agotados o error no reintentable; se conserva la auditoría local.") from None
            except Exception as exc:
                self.usage_incomplete=True
                self.stopped="transport_error"
                raise GeminiError(self.stopped,type(exc).__name__) from None
        usage=raw.get("usageMetadata",{})
        prompt=int(usage.get("promptTokenCount",0));output=int(usage.get("candidatesTokenCount",0));thinking=int(usage.get("thoughtsTokenCount",0))
        cost=(prompt*rate_in+(output+thinking)*rate_out)/1e6
        self.estimated_cost_usd+=cost
        for k,v in (("prompt",prompt),("output",output),("thinking",thinking)):self.tokens[k]+=v
        version=raw.get("modelVersion",self.model);self.model_versions.add(version)
        candidates=raw.get("candidates",[])
        if not candidates or candidates[0].get("finishReason")!="STOP":
            raise GeminiError("incomplete_response")
        content="".join(p.get("text","") for p in candidates[0].get("content",{}).get("parts",[]) if not p.get("thought"))
        try:answer=json.loads(content)
        except (ValueError,TypeError):raise GeminiError("invalid_json") from None
        if not isinstance(answer,dict):raise GeminiError("invalid_json_object")
        return {"proposal":answer,"model_version":version,"usage":usage,
                "estimated_standard_cost_usd":round(cost,8),"elapsed_seconds":round(time.monotonic()-started,3),
                "request_sha256":hashlib.sha256(body).hexdigest(),
                "request":payload}
