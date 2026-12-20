import sys
import time
import numpy as np
import os
from pathlib import Path
from urllib.parse import urlsplit
import math
from typing import NamedTuple
from tqdm import tqdm
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from .config import CONFIG, LOGPROBS, MPNET_DIR, POST_RETRIES, PROB_TIMEOUT


def load_offline_embedding():
    from sentence_transformers import SentenceTransformer

    explicit = MPNET_DIR.strip()
    candidates = ([explicit] if explicit else [
        str(Path(__file__).resolve().parents[2] / "models" / "all-mpnet-base-v2"),
        str(Path.home() / "DaiMa" / "models" / "all-mpnet-base-v2"),
        str(Path.home() / "DaiMa" / "ProtoBC" / "models" / "all-mpnet-base-v2"),
        "sentence-transformers/all-mpnet-base-v2",
    ])
    errors = []
    for candidate in candidates:
        try:
            model = SentenceTransformer(candidate, local_files_only=True)
            vec = model.encode("offline embedding preflight", convert_to_numpy=True)
            if vec.ndim != 1 or not np.isfinite(vec).all() or np.linalg.norm(vec) == 0:
                raise RuntimeError("Invalid embedding output")
            print(f"[EMBEDDING PASS] offline model={candidate}, dimension={len(vec)}", flush=True)
            return model, candidate
        except Exception as exc:
            errors.append(f"{candidate}: {type(exc).__name__}: {exc}")
    raise RuntimeError(
        "Offline semantic embedding model unavailable. Copy a complete all-mpnet-base-v2 "
        "model directory to the server and set MPNET_DIR to its absolute path. "
        "No random/hash embeddings are used.\n" + "\n".join(errors)
    )


class TokenPiece(NamedTuple):
    token_id: int
    raw: bytes


    def retrieval_value(self):
        try:
            return self.raw.decode("utf-8")
        except UnicodeDecodeError:
            return self.raw


class InferenceAPIError(RuntimeError):
    pass


class LLMClient:
    _embedding_model = None
    _model_info = {}


    @classmethod
    def discover_model(cls, max_retries=POST_RETRIES):
        base_url = CONFIG["base_url"].strip().rstrip("/")
        if base_url.endswith("/v1"):
            base_url = base_url[:-3].rstrip("/")
        try:
            parts = urlsplit(base_url)
            valid = (parts.scheme in {"http", "https"} and parts.hostname
                     and not parts.username and not parts.password
                     and not parts.query and not parts.fragment
                     and (parts.port is None or parts.port > 0))
        except ValueError:
            valid = False
        if not valid:
            raise InferenceAPIError(
                "推理服务地址格式无效。请用 base_url 指定 HTTP(S) 地址；"
                "密钥通过 FEDMR_API_KEY 配置。"
            )
        preferred = CONFIG["model"]
        cache_key = (base_url, preferred)
        if cache_key not in cls._model_info:
            endpoint = base_url + "/v1/models"
            print(f"[API] GET {endpoint}", flush=True)
            try:
                with requests.Session() as session:
                    session.headers.update(cls.auth_headers())
                    session.mount(parts.scheme + "://", HTTPAdapter(max_retries=Retry(
                        total=max_retries, backoff_factor=0.4,
                        status_forcelist=(429, 500, 502, 503, 504), raise_on_status=False,
                    )))
                    response = session.get(endpoint, timeout=10.0)
                    response.raise_for_status()
                    body = response.json()
            except requests.Timeout as exc:
                raise InferenceAPIError(
                    f"请求 {endpoint} 超时。请检查运行脚本的机器能否连到推理服务。"
                ) from exc
            except requests.ConnectionError as exc:
                raise InferenceAPIError(
                    f"无法连接 {endpoint}（{exc}）。请检查服务是否正在监听，"
                    "或用 base_url 填写实际地址和端口。"
                ) from exc
            except requests.HTTPError as exc:
                raise InferenceAPIError(
                    f"{endpoint} 返回 HTTP {exc.response.status_code}。请检查服务地址和访问权限。"
                ) from exc
            except ValueError as exc:
                raise InferenceAPIError(f"{endpoint} 没有返回有效的 JSON 模型列表。") from exc
            rows = body.get("data") if isinstance(body, dict) else None
            models = {
                item["id"]: item for item in rows
                if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]
            } if isinstance(rows, list) else {}
            if not models:
                raise InferenceAPIError(f"{endpoint} 没有返回已加载的模型。")
            ids = list(models)
            if preferred and preferred not in ids:
                raise InferenceAPIError(f"CONFIG 中的 model={preferred} 不在服务的模型列表 {ids} 中。")
            if not preferred:
                matches = [x for x in ids if "llama" in x.lower() and "8b" in x.lower()]
                if len(matches) == 1:
                    preferred = matches[0]
                elif len(ids) == 1:
                    preferred = ids[0]
                else:
                    raise InferenceAPIError(f"服务返回多个模型 {ids}。请用 CONFIG 中的 model 指定模型 ID。")
            meta = models[preferred].get("meta")
            vocab_size = meta.get("n_vocab") if isinstance(meta, dict) else None
            if type(vocab_size) is not int or vocab_size < 2:
                vocab_size = 128256
            cls._model_info[cache_key] = preferred, vocab_size
        model, vocab_size = cls._model_info[cache_key]
        return base_url, model, vocab_size


    @staticmethod
    def auth_headers():
        api_key = os.environ.get("FEDMR_API_KEY")
        return {"Authorization": "Bearer " + api_key} if api_key else {}


    def __init__(self, load_embedding=True, max_retries=POST_RETRIES):
        try:
            self.post_retries = int(max_retries)
            self.prob_timeout = float(PROB_TIMEOUT)
            if self.post_retries < 0 or not math.isfinite(self.prob_timeout) or self.prob_timeout <= 0:
                raise ValueError
        except ValueError as exc:
            raise InferenceAPIError(
                "POST_RETRIES 必须是非负整数，PROB_TIMEOUT 必须是正数（秒）。"
            ) from exc
        self.base_url, self.model, self.vocab_size = self.discover_model(max_retries)
        self.session = requests.Session()
        self.session.headers.update(self.auth_headers())
        if load_embedding:
            if LLMClient._embedding_model is None:
                LLMClient._embedding_model, LLMClient._embedding_source = load_offline_embedding()
            self.embedding_model = LLMClient._embedding_model
            self.embedding_source = LLMClient._embedding_source
        self.top_k = int(LOGPROBS)
        self.expanded_token_count = 0
        self._bos_tokens = None
        print(f"[LLM] {self.base_url}/v1 | model={self.model} | vocab={self.vocab_size} | logprobs={self.top_k}",
              flush=True)


    def _post_inference(self, path, payload, read_timeout):

        retryable_status = {408, 429, 500, 502, 503, 504}
        delay = 5
        for attempt in range(self.post_retries + 1):
            try:
                response = self.session.post(
                    self.base_url + path, json=payload, timeout=(10, read_timeout)
                )
                response.raise_for_status()
                return response
            except (requests.Timeout, requests.ConnectionError,
                    requests.exceptions.ChunkedEncodingError, requests.HTTPError) as exc:
                if isinstance(exc, requests.HTTPError):
                    status = exc.response.status_code
                    if status not in retryable_status:
                        raise
                    reason = f"HTTP {status}"
                else:
                    reason = type(exc).__name__
                if attempt == self.post_retries:
                    raise
                tqdm.write(f"[API RETRY] {path} {reason}，{delay} 秒后重试"
                           f"（{attempt + 1}/{self.post_retries}）", file=sys.stderr)
                time.sleep(delay)
                delay = min(30, delay * 2)


    def tokenize(self, text, with_pieces=False, add_special=False):
        response = self._post_inference(
            "/tokenize",
            {"content": text, "add_special": add_special, "with_pieces": with_pieces},
            read_timeout=60,
        )
        return response.json()["tokens"]


    def tokenize_text(self, text):
        pieces = []
        for token in self.tokenize(text, with_pieces=True):
            if not isinstance(token, dict) or type(token.get("id")) is not int:
                raise RuntimeError("/tokenize must return tokens with integer IDs")
            piece = token.get("piece")
            if isinstance(piece, str):
                raw = piece.encode("utf-8")
            elif isinstance(piece, list) and all(type(b) is int and 0 <= b <= 255 for b in piece):
                raw = bytes(piece)
            else:
                raise RuntimeError("/tokenize returned an invalid string or byte-array piece")
            pieces.append(TokenPiece(token["id"], raw))
        if b"".join(piece.raw for piece in pieces) != text.encode("utf-8"):
            raise RuntimeError("Token pieces do not reconstruct input; cannot score this text faithfully")
        return pieces


    def get_bos_token(self):
        if self._bos_tokens is None:
            plain = self.tokenize("Hello")
            special = self.tokenize("Hello", add_special=True)
            if not plain or any(type(token) is not int for token in plain):
                raise InferenceAPIError("无法验证 tokenizer 的普通 token ID。")
            if special == plain:
                self._bos_tokens = ()
            elif len(special) == len(plain) + 1 and special[1:] == plain and type(special[0]) is int:
                self._bos_tokens = (special[0],)
            else:
                raise InferenceAPIError("无法验证 tokenizer 的起始 token。")
        return self._bos_tokens[0] if self._bos_tokens else None


    def get_embedding(self, context):
        vec = self.embedding_model.encode(context, convert_to_numpy=True)
        norm = np.linalg.norm(vec)
        return (vec / norm).astype(np.float32) if norm > 0 else vec.astype(np.float32)


    @staticmethod
    def parse_probabilities(body, *, by_id=False):
        out = {}

        def add(token, value, logarithmic):
            valid_token = type(token) is int if by_id else isinstance(token, str) and bool(token)
            if not valid_token or value is None:
                return
            try:
                v = float(value)
                if logarithmic:
                    if v > 1e-6:
                        raise RuntimeError("概率 API 返回了正的 logprob，无法用于 PPL")
                    v = math.exp(v)
                if math.isfinite(v) and 0 <= v <= 1:
                    out[token] = v
            except (ValueError, TypeError, OverflowError):
                pass

        def entries(items, log=True):
            if isinstance(items, dict):
                for token, value in items.items():
                    add(token, value, log)
            elif isinstance(items, list):
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    token = (item.get("id", item.get("token_id")) if by_id else
                             item.get("token", item.get("tok_str", item.get("content"))))
                    if "logprob" in item:
                        add(token, item["logprob"], True)
                    elif "prob" in item:
                        add(token, item["prob"], False)

        def row(item):
            if not isinstance(item, dict):
                return
            entries(item.get("top_logprobs"))
            entries(item.get("top_probs"), False)
            entries(item.get("probs"), False)
            if not by_id:
                entries([item])
        choices = body.get("choices") or []
        if choices and isinstance(choices[0], dict):
            lp = choices[0].get("logprobs") or {}
            if isinstance(lp, dict):
                tops = lp.get("top_logprobs") or []
                if isinstance(tops, list) and tops:
                    entries(tops[0])
                elif isinstance(tops, dict):
                    entries(tops)
                tokens = lp.get("tokens") or []
                values = lp.get("token_logprobs") or []
                if tokens and values:
                    add(tokens[0], values[0], True)
                content = lp.get("content") or []
                if isinstance(content, list) and content:
                    row(content[0])
            elif isinstance(lp, list) and lp:
                row(lp[0])
        for key in ("completion_probabilities", "probs"):
            rows = body.get(key)
            if isinstance(rows, list) and rows:
                row(rows[0])
        return out


    def get_next_token_probabilities(self, context, top_k=None, *, by_id=False):

        k = max(1, self.top_k if top_k is None else top_k)
        common = {"prompt": context, "stream": False, "temperature": -1.0,
                  "top_k": 0, "top_p": 1.0, "min_p": 0.0,
                  "repeat_penalty": 1.0, "presence_penalty": 0.0,
                  "frequency_penalty": 0.0, "post_sampling_probs": False}
        if by_id:

            common["grammar"] = 'root ::= "x"'
            common["response_fields"] = ["completion_probabilities", "probs", "truncated"]
        routes = [
            ("/completion", {**common, "n_predict": 1, "n_probs": k}),
            ("/v1/completions", {**common, "model": self.model,
                                  "max_tokens": 1, "logprobs": k,
                                  "n_probs": k, "echo": False}),
        ]
        selected = getattr(self, "_prob_route", None)
        if selected:
            routes.sort(key=lambda x: x[0] != selected)
        errors = []
        for path, payload in routes:
            try:
                response = self._post_inference(path, payload, self.prob_timeout)
                body = response.json()
                if body.get("truncated"):
                    raise RuntimeError("Inference endpoint truncated the token prefix")
                probs = self.parse_probabilities(body, by_id=by_id)

                if len(probs) < min(k, 2) or not any(v > 0 for v in probs.values()):
                    raise RuntimeError(f"insufficient probabilities ({len(probs)})")
                if selected != path:
                    print(f"[PROBABILITY API PASS] {path} | candidates={len(probs)}", flush=True)
                self._prob_route = path
                return probs
            except (requests.RequestException, ValueError, RuntimeError) as exc:
                errors.append(f"{path}: {type(exc).__name__}: {exc}")
        raise RuntimeError("No usable token probabilities from either endpoint: " + " | ".join(errors))


    def get_token_probability(self, context, target_token, top_k=150):
        by_id = isinstance(target_token, int)
        initial_k = max(1, min(top_k, self.top_k))
        probability = self.get_next_token_probabilities(context, initial_k, by_id=by_id).get(target_token)
        if probability is not None and probability > 0:
            return probability
        if not by_id:
            raise RuntimeError("Target was absent from text logprobs; use a token ID to score it")

        for candidates in sorted({150, 1024, 8192, self.vocab_size}):
            if not initial_k < candidates <= self.vocab_size:
                continue
            probability = self.get_next_token_probabilities(
                context, candidates, by_id=True
            ).get(target_token)
            if probability is not None and probability > 0:
                self.expanded_token_count += 1
                return probability
        raise RuntimeError(f"The model returned no positive probability for target token {target_token}")


    def preflight(self, check_embedding=True):
        pieces = self.tokenize_text("Hello 中文 🧪!")
        prefix_length = next(
            (i + 1 for i, piece in enumerate(pieces) if isinstance(piece.retrieval_value(), bytes)), 1
        )
        prefix_ids = prompt_start(self) + [piece.token_id for piece in pieces[:prefix_length]]
        probability = self.get_token_probability(prefix_ids, pieces[prefix_length].token_id)
        if not 0 < probability <= 1:
            raise InferenceAPIError("目标 token 的概率超出有效范围。")
        bos = self.get_bos_token()
        detail = f"tokens={len(pieces)} | BOS={bos} | 目标 token 概率={probability:.8g}"
        if check_embedding:
            detail += f" | embedding={self.get_embedding('Hello world!').shape}"
        print(f"[PREFLIGHT PASS] {detail}", flush=True)


def prompt_start(llm):
    bos = llm.get_bos_token()
    return [] if bos is None else [bos]
