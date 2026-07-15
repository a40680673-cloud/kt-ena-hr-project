"""멀티유저/멀티세션 RAG 챗봇 — Supabase user 테이블 기반 로그인 + 세션/벡터 저장."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import secrets
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client

# ──────────────────────────────────────────────
# 경로 및 환경 변수
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"
LOGO_PATH = PROJECT_ROOT / "logo.png"

load_dotenv(dotenv_path=ENV_PATH)

MODEL_NAME = "gpt-4o-mini"
VECTOR_BATCH_SIZE = 10
PBKDF2_ITERATIONS = 120_000

ANSWER_FORMAT_INSTRUCTION = """
답변은 반드시 헤딩(# ## ###)을 사용하여 구조화하세요.
주요 주제는 # (H1)로, 세부 내용은 ## (H2)로, 구체적 설명은 ### (H3)로 구분하세요.
답변은 서술형으로 작성하되 존대말을 사용하세요.
완전한 문장으로 서술하세요.
구분선(---, ===, ___) 사용 금지.
취소선(~~텍스트~~) 사용 금지.
참조 표시나 출처 문구 사용 금지.
"""

RAG_SYSTEM_PROMPT = (
    "너는 매우 친절한 선생님이야. 답변은 매우 쉽게 중학생 레벨에서 이해할 수 있도록 해줘. "
    "그러나 내용은 생략하는 것 없이 모두 답을 해줘. 모르면 모른다고 답해줘. 말투는 존대말 한글로 해줘. "
    + ANSWER_FORMAT_INSTRUCTION
)

DIRECT_LLM_SYSTEM_PROMPT = (
    "당신은 친절하고 유능한 AI 어시스턴트입니다. "
    + ANSWER_FORMAT_INSTRUCTION
)

FOLLOW_UP_SYSTEM_PROMPT = (
    "사용자와 AI의 대화를 바탕으로, 사용자가 이어서 물어볼 만한 질문 3개를 생성하세요. "
    "각 질문은 한 줄로 작성하고, 번호 없이 질문만 줄바꿈으로 구분하세요. "
    "질문만 출력하고 다른 설명은 하지 마세요."
)

TITLE_SYSTEM_PROMPT = (
    "첫 질문과 답변을 보고 세션 제목을 한글로 짧게(12자 이내) 만들어 주세요. "
    "따옴표나 설명 없이 제목만 출력하세요."
)


# ──────────────────────────────────────────────
# 로깅
# ──────────────────────────────────────────────
def setup_logging() -> logging.Logger:
    logger = logging.getLogger("multiusers")
    logger.setLevel(logging.WARNING)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Streamlit Cloud 등 read-only 환경에서는 파일 로그 생성이 불가할 수 있음
    log_candidates = [
        PROJECT_ROOT / "logs",
        Path(tempfile.gettempdir()) / "ktana_logs",
    ]
    file_handler: logging.Handler | None = None
    for log_dir in log_candidates:
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / f"multiusers_{datetime.now().strftime('%Y%m%d')}.log"
            candidate = logging.FileHandler(log_file, encoding="utf-8")
            candidate.setLevel(logging.WARNING)
            candidate.setFormatter(formatter)
            file_handler = candidate
            break
        except OSError:
            continue

    if file_handler is not None:
        logger.addHandler(file_handler)
    else:
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(logging.WARNING)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    logger.propagate = False

    for noisy in ("httpx", "httpcore", "urllib3", "openai", "langchain", "supabase"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return logger


LOGGER = setup_logging()


# ──────────────────────────────────────────────
# 설정 로딩 (st.secrets 우선 → .env / os.getenv)
# ──────────────────────────────────────────────
def get_config_value(key: str) -> str:
    try:
        if key in st.secrets:
            value = st.secrets.get(key)
            if value is not None and str(value).strip():
                return str(value).strip()
    except Exception:
        pass
    return (os.getenv(key) or "").strip()


def load_runtime_config() -> dict[str, str]:
    return {
        "OPENAI_API_KEY": get_config_value("OPENAI_API_KEY"),
        "SUPABASE_URL": get_config_value("SUPABASE_URL"),
        "SUPABASE_ANON_KEY": get_config_value("SUPABASE_ANON_KEY"),
    }


# ──────────────────────────────────────────────
# 유틸리티
# ──────────────────────────────────────────────
def remove_separators(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"~~(.+?)~~", r"\1", text, flags=re.DOTALL)
    cleaned = re.sub(r"^[\-\=_]{3,}\s*$", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def format_memory_context(memory: list[dict[str, str]], limit: int = 50) -> str:
    recent = memory[-limit:]
    lines: list[str] = []
    for item in recent:
        role = "사용자" if item["role"] == "user" else "어시스턴트"
        lines.append(f"{role}: {item['content']}")
    return "\n".join(lines)


def append_follow_up_section(answer: str, follow_up_questions: list[str]) -> str:
    section_lines = ["### 💡 다음에 물어볼 수 있는 질문들"]
    for idx, question in enumerate(follow_up_questions[:3], start=1):
        section_lines.append(f"{idx}. {question.strip()}")
    return f"{answer.rstrip()}\n\n" + "\n".join(section_lines)


def parse_follow_up_questions(raw_text: str) -> list[str]:
    questions: list[str] = []
    for line in raw_text.splitlines():
        cleaned = re.sub(r"^\d+[\.\)]\s*", "", line.strip())
        if cleaned:
            questions.append(cleaned)
    return questions[:3]


def missing_keys_message(config: dict[str, str]) -> list[str]:
    missing: list[str] = []
    if not config.get("OPENAI_API_KEY"):
        missing.append("OPENAI_API_KEY")
    if not config.get("SUPABASE_URL"):
        missing.append("SUPABASE_URL")
    if not config.get("SUPABASE_ANON_KEY"):
        missing.append("SUPABASE_ANON_KEY")
    return missing


def get_supabase_client(config: dict[str, str]) -> Client | None:
    url = config.get("SUPABASE_URL") or ""
    key = config.get("SUPABASE_ANON_KEY") or ""
    if not url or not key:
        return None
    try:
        return create_client(url, key)
    except Exception as exc:
        LOGGER.error("Supabase 클라이언트 생성 실패: %s", exc)
        return None


def get_llm(api_key: str, temperature: float = 0.7) -> ChatOpenAI:
    return ChatOpenAI(
        model=MODEL_NAME,
        temperature=temperature,
        openai_api_key=api_key,
        streaming=True,
    )


def get_embeddings(api_key: str) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(openai_api_key=api_key)


# ──────────────────────────────────────────────
# 비밀번호 해시 (평문 저장 금지)
# ──────────────────────────────────────────────
def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algorithm, iterations_str, salt, digest_hex = stored.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        iterations = int(iterations_str)
        check = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            iterations,
        )
        return secrets.compare_digest(check.hex(), digest_hex)
    except Exception:
        return False


# ──────────────────────────────────────────────
# 사용자 인증 (user 테이블 — Supabase Auth 미사용)
# ──────────────────────────────────────────────
def find_user_by_login_id(client: Client, login_id: str) -> dict[str, Any] | None:
    result = (
        client.table("user")
        .select("id, login_id, password, created_at")
        .eq("login_id", login_id)
        .limit(1)
        .execute()
    )
    if not result.data:
        return None
    return dict(result.data[0])


def register_user(client: Client, login_id: str, password: str) -> tuple[bool, str]:
    login_id = login_id.strip()
    if not login_id or not password:
        return False, "아이디와 비밀번호를 입력해 주세요."
    if len(login_id) < 3:
        return False, "아이디는 3자 이상이어야 합니다."
    if len(password) < 4:
        return False, "비밀번호는 4자 이상이어야 합니다."

    existing = find_user_by_login_id(client, login_id)
    if existing:
        return False, "이미 사용 중인 아이디입니다."

    try:
        client.table("user").insert(
            {
                "login_id": login_id,
                "password": hash_password(password),
            }
        ).execute()
        return True, "회원가입이 완료되었습니다. 로그인해 주세요."
    except Exception as exc:
        LOGGER.error("회원가입 실패: %s", exc)
        return False, f"회원가입 실패: {exc}"


def authenticate_user(
    client: Client, login_id: str, password: str
) -> tuple[dict[str, Any] | None, str]:
    login_id = login_id.strip()
    if not login_id or not password:
        return None, "아이디와 비밀번호를 입력해 주세요."

    user = find_user_by_login_id(client, login_id)
    if not user:
        return None, "아이디 또는 비밀번호가 올바르지 않습니다."
    if not verify_password(password, str(user.get("password") or "")):
        return None, "아이디 또는 비밀번호가 올바르지 않습니다."

    return {
        "id": str(user["id"]),
        "login_id": str(user["login_id"]),
    }, "로그인 성공"


def current_user_id() -> str | None:
    user = st.session_state.get("auth_user")
    if not user:
        return None
    return str(user.get("id") or "") or None


# ──────────────────────────────────────────────
# Supabase 세션 / 메시지 / 벡터 (항상 user_id 필터)
# ──────────────────────────────────────────────
def fetch_sessions(client: Client, user_id: str) -> list[dict[str, Any]]:
    result = (
        client.table("chat_sessions")
        .select("id, title, processed_files, created_at, updated_at, user_id")
        .eq("user_id", user_id)
        .order("updated_at", desc=True)
        .execute()
    )
    return list(result.data or [])


def fetch_messages(client: Client, session_id: str, user_id: str) -> list[dict[str, str]]:
    result = (
        client.table("chat_messages")
        .select("role, content, created_at")
        .eq("session_id", session_id)
        .eq("user_id", user_id)
        .order("created_at")
        .execute()
    )
    return [
        {"role": row["role"], "content": row["content"]}
        for row in (result.data or [])
    ]


def fetch_vector_file_names(client: Client, session_id: str | None = None) -> list[str]:
    query = client.table("vector_documents").select("file_name")
    if session_id:
        query = query.eq("session_id", session_id)
    result = query.execute()
    names = sorted({row["file_name"] for row in (result.data or []) if row.get("file_name")})
    return names


def session_belongs_to_user(client: Client, session_id: str, user_id: str) -> bool:
    result = (
        client.table("chat_sessions")
        .select("id")
        .eq("id", session_id)
        .eq("user_id", user_id)
        .limit(1)
        .execute()
    )
    return bool(result.data)


def generate_session_title(api_key: str, first_question: str, first_answer: str) -> str:
    if not api_key:
        return (first_question or "새 세션")[:20]
    try:
        llm = ChatOpenAI(
            model=MODEL_NAME,
            temperature=0.3,
            openai_api_key=api_key,
        )
        response = llm.invoke(
            [
                SystemMessage(content=TITLE_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"질문:\n{first_question}\n\n"
                        f"답변:\n{first_answer[:800]}"
                    )
                ),
            ]
        )
        title = remove_separators(str(response.content)).strip().strip("\"'")
        return title[:40] if title else (first_question or "새 세션")[:20]
    except Exception as exc:
        LOGGER.warning("세션 제목 생성 실패: %s", exc)
        return (first_question or "새 세션")[:20]


def insert_messages(
    client: Client,
    session_id: str,
    user_id: str,
    messages: list[dict[str, str]],
) -> None:
    if not messages:
        return
    payload = [
        {
            "session_id": session_id,
            "user_id": user_id,
            "role": msg["role"],
            "content": msg["content"],
        }
        for msg in messages
    ]
    client.table("chat_messages").insert(payload).execute()


def replace_session_messages(
    client: Client,
    session_id: str,
    user_id: str,
    messages: list[dict[str, str]],
) -> None:
    (
        client.table("chat_messages")
        .delete()
        .eq("session_id", session_id)
        .eq("user_id", user_id)
        .execute()
    )
    insert_messages(client, session_id, user_id, messages)


def create_session_record(
    client: Client,
    user_id: str,
    title: str,
    processed_files: list[str],
) -> str:
    result = (
        client.table("chat_sessions")
        .insert(
            {
                "user_id": user_id,
                "title": title,
                "processed_files": processed_files,
            }
        )
        .execute()
    )
    return str(result.data[0]["id"])


def update_session_meta(
    client: Client,
    session_id: str,
    user_id: str,
    title: str | None = None,
    processed_files: list[str] | None = None,
) -> None:
    payload: dict[str, Any] = {}
    if title is not None:
        payload["title"] = title
    if processed_files is not None:
        payload["processed_files"] = processed_files
    if not payload:
        payload["updated_at"] = datetime.utcnow().isoformat()
    (
        client.table("chat_sessions")
        .update(payload)
        .eq("id", session_id)
        .eq("user_id", user_id)
        .execute()
    )


def delete_session(client: Client, session_id: str, user_id: str) -> None:
    (
        client.table("chat_sessions")
        .delete()
        .eq("id", session_id)
        .eq("user_id", user_id)
        .execute()
    )


def save_documents_to_supabase(
    client: Client,
    session_id: str,
    documents: list[Document],
    embeddings: OpenAIEmbeddings,
) -> int:
    """file_name/session_id를 명시적으로 포함해 배치 INSERT."""
    if not documents:
        return 0

    texts = [doc.page_content for doc in documents]
    vectors = embeddings.embed_documents(texts)
    rows: list[dict[str, Any]] = []

    for doc, vector in zip(documents, vectors):
        file_name = (
            doc.metadata.get("file_name")
            or doc.metadata.get("source")
            or "unknown.pdf"
        )
        if not isinstance(file_name, str) or not file_name.strip():
            file_name = "unknown.pdf"
        rows.append(
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "embedding": vector,
                "file_name": file_name,
                "session_id": session_id,
            }
        )

    saved = 0
    for start in range(0, len(rows), VECTOR_BATCH_SIZE):
        batch = rows[start : start + VECTOR_BATCH_SIZE]
        client.table("vector_documents").insert(batch).execute()
        saved += len(batch)
    return saved


def copy_vectors_to_session(
    client: Client,
    source_session_id: str,
    target_session_id: str,
) -> int:
    result = (
        client.table("vector_documents")
        .select("content, metadata, embedding, file_name")
        .eq("session_id", source_session_id)
        .execute()
    )
    rows = result.data or []
    if not rows:
        return 0

    payload = [
        {
            "content": row["content"],
            "metadata": row.get("metadata") or {},
            "embedding": row["embedding"],
            "file_name": row["file_name"],
            "session_id": target_session_id,
        }
        for row in rows
    ]
    saved = 0
    for start in range(0, len(payload), VECTOR_BATCH_SIZE):
        batch = payload[start : start + VECTOR_BATCH_SIZE]
        client.table("vector_documents").insert(batch).execute()
        saved += len(batch)
    return saved


def retrieve_documents(
    client: Client,
    embeddings: OpenAIEmbeddings,
    query: str,
    session_id: str | None,
    k: int = 10,
) -> list[Document]:
    """match_vector_documents RPC로 세션 필터 검색."""
    try:
        query_embedding = embeddings.embed_query(query)
        params: dict[str, Any] = {
            "query_embedding": query_embedding,
            "match_count": k,
            "filter_session_id": session_id,
        }
        result = client.rpc("match_vector_documents", params).execute()
        docs: list[Document] = []
        for row in result.data or []:
            metadata = row.get("metadata") or {}
            if row.get("file_name"):
                metadata["file_name"] = row["file_name"]
            if row.get("session_id"):
                metadata["session_id"] = row["session_id"]
            docs.append(
                Document(
                    page_content=row.get("content") or "",
                    metadata=metadata,
                )
            )
        return docs
    except Exception as exc:
        LOGGER.warning("RPC 검색 실패, 폴백 시도: %s", exc)
        return retrieve_documents_fallback(client, embeddings, query, session_id, k)


def retrieve_documents_fallback(
    client: Client,
    embeddings: OpenAIEmbeddings,
    query: str,
    session_id: str | None,
    k: int = 10,
) -> list[Document]:
    """RPC 실패 시 전체 조회 후 세션 필터 + 간단 유사도."""
    query_vec = embeddings.embed_query(query)
    q = client.table("vector_documents").select(
        "content, metadata, file_name, session_id, embedding"
    )
    if session_id:
        q = q.eq("session_id", session_id)
    result = q.limit(200).execute()
    rows = result.data or []
    if not rows:
        return []

    scored: list[tuple[float, Document]] = []
    for row in rows:
        emb = row.get("embedding")
        if not emb:
            continue
        try:
            dot = sum(a * b for a, b in zip(query_vec, emb))
            norm_q = sum(a * a for a in query_vec) ** 0.5
            norm_e = sum(b * b for b in emb) ** 0.5
            similarity = dot / (norm_q * norm_e) if norm_q and norm_e else 0.0
        except Exception:
            continue
        metadata = row.get("metadata") or {}
        metadata["file_name"] = row.get("file_name")
        scored.append(
            (
                similarity,
                Document(page_content=row.get("content") or "", metadata=metadata),
            )
        )
    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored[:k]]


# ──────────────────────────────────────────────
# PDF / LLM
# ──────────────────────────────────────────────
def process_pdf_files(
    uploaded_files: list[Any],
    api_key: str,
) -> tuple[list[Document], list[str], str | None]:
    if not api_key:
        return [], [], "OPENAI_API_KEY가 설정되지 않았습니다."

    all_chunks: list[Document] = []
    processed_names: list[str] = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)

    for uploaded_file in uploaded_files:
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
            for doc in docs:
                doc.metadata["file_name"] = uploaded_file.name
                doc.metadata["source"] = uploaded_file.name

            chunks = splitter.split_documents(docs)
            for chunk in chunks:
                chunk.metadata["file_name"] = uploaded_file.name
            all_chunks.extend(chunks)
            processed_names.append(uploaded_file.name)
        except Exception as exc:
            LOGGER.error("PDF 처리 실패 (%s): %s", uploaded_file.name, exc)
            return [], [], f"'{uploaded_file.name}' 파일 처리 중 오류가 발생했습니다."
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    if not all_chunks:
        return [], [], "PDF에서 텍스트를 추출하지 못했습니다."
    return all_chunks, processed_names, None


def generate_follow_up_questions(llm: ChatOpenAI, user_query: str, answer: str) -> list[str]:
    try:
        messages = [
            SystemMessage(content=FOLLOW_UP_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"사용자 질문:\n{user_query}\n\n"
                    f"AI 답변:\n{answer}\n\n"
                    "위 대화를 바탕으로 후속 질문 3개를 생성하세요."
                )
            ),
        ]
        response = llm.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        questions = parse_follow_up_questions(str(content))
        while len(questions) < 3:
            questions.append("이 주제에 대해 더 자세히 설명해 주실 수 있나요?")
        return questions[:3]
    except Exception as exc:
        LOGGER.warning("후속 질문 생성 실패: %s", exc)
        return [
            "이 내용을 더 쉽게 설명해 주실 수 있나요?",
            "관련된 다른 주제도 알려 주실 수 있나요?",
            "실생활에서 어떻게 활용할 수 있나요?",
        ]


def stream_llm_response(llm: ChatOpenAI, messages: list[Any], placeholder: Any) -> str:
    full_response = ""
    for chunk in llm.stream(messages):
        piece = chunk.content if hasattr(chunk, "content") else str(chunk)
        if isinstance(piece, list):
            piece = "".join(
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in piece
            )
        if piece:
            full_response += piece
            placeholder.markdown(remove_separators(full_response))
    return remove_separators(full_response)


def generate_rag_answer(
    llm: ChatOpenAI,
    user_query: str,
    docs: list[Document],
    conversation_memory: list[dict[str, str]],
    placeholder: Any,
) -> str:
    context = "\n\n".join(doc.page_content for doc in docs) if docs else "(관련 문서 없음)"
    memory_context = format_memory_context(conversation_memory)
    messages = [
        SystemMessage(content=RAG_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"이전 대화:\n{memory_context}\n\n"
                f"참고 문서:\n{context}\n\n"
                f"질문:\n{user_query}"
            )
        ),
    ]
    answer = stream_llm_response(llm, messages, placeholder)
    follow_up = generate_follow_up_questions(llm, user_query, answer)
    final_answer = append_follow_up_section(answer, follow_up)
    placeholder.markdown(final_answer)
    return final_answer


def generate_direct_llm_answer(
    llm: ChatOpenAI,
    user_query: str,
    conversation_memory: list[dict[str, str]],
    placeholder: Any,
) -> str:
    memory_context = format_memory_context(conversation_memory)
    messages = [
        SystemMessage(content=DIRECT_LLM_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"이전 대화:\n{memory_context}\n\n"
                f"현재 질문:\n{user_query}"
            )
        ),
    ]
    answer = stream_llm_response(llm, messages, placeholder)
    follow_up = generate_follow_up_questions(llm, user_query, answer)
    final_answer = append_follow_up_section(answer, follow_up)
    placeholder.markdown(final_answer)
    return final_answer


def update_conversation_memory(
    user_query: str,
    assistant_answer: str,
    conversation_memory: list[dict[str, str]],
) -> None:
    conversation_memory.append({"role": "user", "content": user_query})
    conversation_memory.append({"role": "assistant", "content": assistant_answer})
    if len(conversation_memory) > 50:
        del conversation_memory[:-50]


# ──────────────────────────────────────────────
# 세션 저장/로드 로직
# ──────────────────────────────────────────────
def ensure_working_session(client: Client, user_id: str) -> str:
    """작업 중인 세션이 없으면 생성한다."""
    if st.session_state.current_session_id:
        return st.session_state.current_session_id

    session_id = create_session_record(
        client,
        user_id=user_id,
        title="새 세션",
        processed_files=st.session_state.processed_files,
    )
    st.session_state.current_session_id = session_id
    st.session_state.session_title = "새 세션"
    return session_id


def auto_save_session(client: Client, user_id: str, api_key: str) -> str | None:
    """대화/파일 처리 후 현재 세션을 자동 저장(갱신)한다."""
    try:
        session_id = ensure_working_session(client, user_id)
        title = st.session_state.session_title or "새 세션"

        if st.session_state.chat_history and title in ("새 세션", ""):
            first_q = next(
                (m["content"] for m in st.session_state.chat_history if m["role"] == "user"),
                "",
            )
            first_a = next(
                (
                    m["content"]
                    for m in st.session_state.chat_history
                    if m["role"] == "assistant"
                ),
                "",
            )
            if first_q and first_a:
                title = generate_session_title(api_key, first_q, first_a)
                st.session_state.session_title = title

        update_session_meta(
            client,
            session_id,
            user_id,
            title=title,
            processed_files=st.session_state.processed_files,
        )
        replace_session_messages(
            client, session_id, user_id, st.session_state.chat_history
        )
        return session_id
    except Exception as exc:
        LOGGER.error("자동 세션 저장 실패: %s", exc)
        st.sidebar.error(f"자동 저장 실패: {exc}")
        return None


def manual_insert_session(client: Client, user_id: str, api_key: str) -> str | None:
    """세션저장 버튼: 기존 세션은 유지하고 새로 INSERT."""
    if not st.session_state.chat_history:
        st.sidebar.warning("저장할 대화가 없습니다.")
        return None

    first_q = next(
        (m["content"] for m in st.session_state.chat_history if m["role"] == "user"),
        "새 세션",
    )
    first_a = next(
        (m["content"] for m in st.session_state.chat_history if m["role"] == "assistant"),
        "",
    )
    title = generate_session_title(api_key, first_q, first_a)

    try:
        new_id = create_session_record(
            client,
            user_id=user_id,
            title=title,
            processed_files=list(st.session_state.processed_files),
        )
        insert_messages(client, new_id, user_id, st.session_state.chat_history)

        source_id = st.session_state.current_session_id
        if source_id:
            copy_vectors_to_session(client, source_id, new_id)
        elif st.session_state.pending_chunks:
            embeddings = get_embeddings(api_key)
            save_documents_to_supabase(
                client, new_id, st.session_state.pending_chunks, embeddings
            )
            st.session_state.pending_chunks = []
            st.session_state.has_vectors = True

        st.session_state.current_session_id = new_id
        st.session_state.session_title = title
        st.session_state.selected_session_label = f"{title} ({new_id[:8]})"
        return new_id
    except Exception as exc:
        LOGGER.error("세션 INSERT 실패: %s", exc)
        st.sidebar.error(f"세션 저장 실패: {exc}")
        return None


def load_session(client: Client, session_id: str, user_id: str) -> bool:
    try:
        if not session_belongs_to_user(client, session_id, user_id):
            st.sidebar.error("해당 세션에 접근할 수 없습니다.")
            return False

        session_rows = (
            client.table("chat_sessions")
            .select("id, title, processed_files")
            .eq("id", session_id)
            .eq("user_id", user_id)
            .limit(1)
            .execute()
        )
        if not session_rows.data:
            st.sidebar.error("세션을 찾을 수 없습니다.")
            return False

        row = session_rows.data[0]
        messages = fetch_messages(client, session_id, user_id)
        files = row.get("processed_files") or []
        if isinstance(files, str):
            files = []

        st.session_state.current_session_id = session_id
        st.session_state.session_title = row.get("title") or "세션"
        st.session_state.chat_history = messages
        st.session_state.conversation_memory = list(messages[-50:])
        st.session_state.processed_files = list(files)
        st.session_state.pending_chunks = []
        st.session_state.has_vectors = bool(fetch_vector_file_names(client, session_id))
        st.session_state.selected_session_label = (
            f"{st.session_state.session_title} ({session_id[:8]})"
        )
        return True
    except Exception as exc:
        LOGGER.error("세션 로드 실패: %s", exc)
        st.sidebar.error(f"세션 로드 실패: {exc}")
        return False


def clear_screen_state() -> None:
    st.session_state.chat_history = []
    st.session_state.conversation_memory = []
    st.session_state.processed_files = []
    st.session_state.pending_chunks = []
    st.session_state.has_vectors = False
    st.session_state.current_session_id = None
    st.session_state.session_title = "새 세션"
    st.session_state.selected_session_label = "(새 세션)"
    st.session_state.show_vectordb = False


def logout_user() -> None:
    clear_screen_state()
    st.session_state.auth_user = None
    st.session_state.auth_mode = "login"


# ──────────────────────────────────────────────
# UI
# ──────────────────────────────────────────────
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        h1 { color: #ff69b4 !important; font-size: 1.9rem !important; }
        h2 { color: #ffd700 !important; font-size: 1.6rem !important; }
        h3 { color: #1f77b4 !important; font-size: 1.35rem !important; }

        div[data-testid="stChatMessage"] {
            border-radius: 12px;
            padding: 0.5rem 0.75rem;
            margin-bottom: 0.75rem;
            font-size: 1.25rem !important;
            line-height: 1.7 !important;
        }

        div[data-testid="stChatMessage"] p,
        div[data-testid="stChatMessage"] li,
        div[data-testid="stChatMessage"] span,
        div[data-testid="stChatMessage"] div[data-testid="stMarkdownContainer"] {
            font-size: 1.25rem !important;
            line-height: 1.7 !important;
        }

        div[data-testid="stChatInput"] textarea {
            font-size: 1.2rem !important;
        }

        div.stButton > button {
            background-color: #ff69b4 !important;
            color: white !important;
            border: none !important;
            border-radius: 8px !important;
        }

        div.stButton > button:hover {
            background-color: #ff85c1 !important;
            color: white !important;
        }

        .ena-header-title {
            text-align: center !important;
            font-size: 2.4rem !important;
            line-height: 1.15 !important;
            font-weight: 700 !important;
            margin: 0.5rem 0 1rem 0 !important;
        }

        .ena-header-title .ena-blue {
            color: #1f77b4 !important;
            font-size: 2.4rem !important;
        }

        .ena-header-title .ena-gold {
            color: #ffd700 !important;
            font-size: 2.4rem !important;
        }

        .ena-auth-box {
            max-width: 420px;
            margin: 1.5rem auto 0 auto;
            padding: 1.25rem 1.5rem;
            border: 1px solid #f0b6d0;
            border-radius: 12px;
            background: #fff7fb;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    left_col, center_col, right_col = st.columns([1, 2, 1])
    with left_col:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=180)
        else:
            st.markdown("## 📚")
    with center_col:
        st.markdown(
            """
            <div class="ena-header-title">
                <span class="ena-blue">ENA</span>
                <span class="ena-gold">RAG 챗봇</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right_col:
        st.empty()


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "chat_history": [],
        "conversation_memory": [],
        "processed_files": [],
        "pending_chunks": [],
        "has_vectors": False,
        "current_session_id": None,
        "session_title": "새 세션",
        "selected_session_label": "(새 세션)",
        "show_vectordb": False,
        "rag_enabled": True,
        "auth_user": None,
        "auth_mode": "login",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_auth_page(client: Client | None) -> None:
    st.markdown('<div class="ena-auth-box">', unsafe_allow_html=True)
    st.subheader("로그인 / 회원가입")
    st.caption("Supabase Auth가 아닌 `user` 테이블 기반으로 로그인합니다.")

    mode = st.radio(
        "모드",
        ["로그인", "회원가입"],
        horizontal=True,
        index=0 if st.session_state.auth_mode == "login" else 1,
    )
    st.session_state.auth_mode = "login" if mode == "로그인" else "signup"

    login_id = st.text_input("아이디 (login_id)", key="auth_login_id")
    password = st.text_input("비밀번호", type="password", key="auth_password")

    if client is None:
        st.error("Supabase 연결이 필요합니다. SUPABASE_URL / SUPABASE_ANON_KEY를 확인하세요.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    if st.session_state.auth_mode == "login":
        if st.button("로그인", use_container_width=True):
            user, message = authenticate_user(client, login_id, password)
            if user:
                clear_screen_state()
                st.session_state.auth_user = user
                st.success(message)
                st.rerun()
            else:
                st.error(message)
    else:
        if st.button("회원가입", use_container_width=True):
            ok, message = register_user(client, login_id, password)
            if ok:
                st.success(message)
                st.session_state.auth_mode = "login"
            else:
                st.error(message)

    st.markdown("</div>", unsafe_allow_html=True)


def render_chat_history() -> None:
    for message in st.session_state.chat_history:
        role = "user" if message["role"] == "user" else "assistant"
        with st.chat_message(role):
            st.markdown(message["content"])


def render_sidebar(client: Client | None, config: dict[str, str]) -> None:
    user = st.session_state.auth_user
    user_id = str(user["id"])
    api_key = config.get("OPENAI_API_KEY") or ""

    st.sidebar.header("⚙️ 설정")
    st.sidebar.text(f"모델: {MODEL_NAME}")
    st.sidebar.text(f"사용자: {user.get('login_id')}")
    if st.sidebar.button("로그아웃", use_container_width=True):
        logout_user()
        st.rerun()

    st.session_state.rag_enabled = (
        st.sidebar.radio("RAG (PDF 검색)", ["RAG 사용", "사용 안 함"], index=0)
        == "RAG 사용"
    )

    uploaded_files = st.sidebar.file_uploader(
        "PDF 파일 업로드",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.sidebar.button("파일 처리하기"):
        if not uploaded_files:
            st.sidebar.warning("업로드할 PDF 파일을 선택해 주세요.")
        elif not api_key:
            st.sidebar.error("OPENAI_API_KEY가 설정되지 않았습니다.")
        elif client is None:
            st.sidebar.error("Supabase 연결이 필요합니다. SUPABASE_URL / SUPABASE_ANON_KEY를 확인하세요.")
        else:
            with st.sidebar.spinner("PDF를 처리하고 벡터 DB에 저장하는 중..."):
                chunks, names, error = process_pdf_files(uploaded_files, api_key)
                if error:
                    st.sidebar.error(error)
                else:
                    try:
                        session_id = ensure_working_session(client, user_id)
                        embeddings = get_embeddings(api_key)
                        saved = save_documents_to_supabase(
                            client, session_id, chunks, embeddings
                        )
                        merged = list(
                            dict.fromkeys(st.session_state.processed_files + names)
                        )
                        st.session_state.processed_files = merged
                        st.session_state.has_vectors = True
                        st.session_state.pending_chunks = []
                        auto_save_session(client, user_id, api_key)
                        st.sidebar.success(
                            f"{len(names)}개 PDF 처리 완료 (청크 {saved}개 저장)."
                        )
                    except Exception as exc:
                        LOGGER.error("벡터 저장 실패: %s", exc)
                        st.sidebar.error(f"벡터 저장 실패: {exc}")

    if st.session_state.processed_files:
        st.sidebar.write("처리된 파일:")
        for name in st.session_state.processed_files:
            st.sidebar.write(f"- {name}")

    st.sidebar.markdown("---")
    st.sidebar.subheader("🗂️ 세션 관리")

    sessions: list[dict[str, Any]] = []
    if client is not None:
        try:
            sessions = fetch_sessions(client, user_id)
        except Exception as exc:
            st.sidebar.error(f"세션 목록 조회 실패: {exc}")

    options = ["(새 세션)"]
    label_to_id: dict[str, str] = {}
    for row in sessions:
        label = f"{row['title']} ({str(row['id'])[:8]})"
        options.append(label)
        label_to_id[label] = str(row["id"])

    current_label = st.session_state.selected_session_label
    if current_label not in options:
        current_label = "(새 세션)"
        st.session_state.selected_session_label = current_label

    selected = st.sidebar.selectbox(
        "세션 선택",
        options,
        index=options.index(current_label),
    )

    if selected != st.session_state.selected_session_label:
        st.session_state.selected_session_label = selected
        if selected == "(새 세션)":
            clear_screen_state()
            st.rerun()
        elif client is not None and selected in label_to_id:
            if load_session(client, label_to_id[selected], user_id):
                st.rerun()

    col1, col2 = st.sidebar.columns(2)
    with col1:
        if st.button("세션저장", use_container_width=True):
            if client is None:
                st.sidebar.error("Supabase 연결이 필요합니다.")
            else:
                new_id = manual_insert_session(client, user_id, api_key)
                if new_id:
                    st.sidebar.success("세션을 새로 저장했습니다.")
                    st.rerun()
    with col2:
        if st.button("세션로드", use_container_width=True):
            if client is None:
                st.sidebar.error("Supabase 연결이 필요합니다.")
            elif selected == "(새 세션)":
                st.sidebar.warning("로드할 세션을 선택해 주세요.")
            else:
                if load_session(client, label_to_id[selected], user_id):
                    st.sidebar.success("세션을 로드했습니다.")
                    st.rerun()

    col3, col4 = st.sidebar.columns(2)
    with col3:
        if st.button("세션삭제", use_container_width=True):
            if client is None:
                st.sidebar.error("Supabase 연결이 필요합니다.")
            else:
                target_id = st.session_state.current_session_id
                if selected != "(새 세션)" and selected in label_to_id:
                    target_id = label_to_id[selected]
                if not target_id:
                    st.sidebar.warning("삭제할 세션이 없습니다.")
                else:
                    try:
                        delete_session(client, target_id, user_id)
                        clear_screen_state()
                        st.sidebar.success("세션을 삭제했습니다.")
                        st.rerun()
                    except Exception as exc:
                        st.sidebar.error(f"삭제 실패: {exc}")
    with col4:
        if st.button("화면초기화", use_container_width=True):
            clear_screen_state()
            st.rerun()

    if st.sidebar.button("vectordb", use_container_width=True):
        st.session_state.show_vectordb = True

    if st.session_state.show_vectordb:
        st.sidebar.markdown("**Vector DB 파일 목록**")
        if client is None:
            st.sidebar.warning("Supabase 연결이 필요합니다.")
        else:
            try:
                names = fetch_vector_file_names(
                    client, st.session_state.current_session_id
                )
                if not names and st.session_state.processed_files:
                    names = list(st.session_state.processed_files)
                if names:
                    for name in names:
                        st.sidebar.write(f"- {name}")
                else:
                    st.sidebar.info("저장된 벡터 파일이 없습니다.")
            except Exception as exc:
                st.sidebar.error(f"vectordb 조회 실패: {exc}")

    st.sidebar.markdown("---")
    st.sidebar.subheader("현재 상태")
    st.sidebar.text(f"세션: {st.session_state.session_title}")
    st.sidebar.text(f"파일 수: {len(st.session_state.processed_files)}")
    st.sidebar.text(f"대화 수: {len(st.session_state.chat_history)}")
    st.sidebar.text(f"벡터: {'있음' if st.session_state.has_vectors else '없음'}")


def handle_user_input(
    user_query: str,
    client: Client | None,
    config: dict[str, str],
) -> None:
    api_key = config.get("OPENAI_API_KEY") or ""
    user_id = current_user_id()
    if not user_id:
        st.error("로그인이 필요합니다.")
        return

    st.session_state.chat_history.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    if not api_key:
        error_message = (
            "⚠️ OPENAI_API_KEY가 설정되지 않았습니다.\n\n"
            "키를 설정한 뒤 다시 시도해 주세요."
        )
        st.session_state.chat_history.append({"role": "assistant", "content": error_message})
        update_conversation_memory(
            user_query, error_message, st.session_state.conversation_memory
        )
        with st.chat_message("assistant"):
            st.error(error_message)
        return

    with st.chat_message("assistant"):
        placeholder = st.empty()
        try:
            llm = get_llm(api_key)
            use_rag = st.session_state.rag_enabled and (
                st.session_state.has_vectors or bool(st.session_state.current_session_id)
            )

            if use_rag:
                if client is None:
                    warning = "⚠️ RAG 검색을 위해 Supabase 연결이 필요합니다."
                    placeholder.warning(warning)
                    final_answer = warning
                else:
                    session_id = st.session_state.current_session_id
                    if session_id and not session_belongs_to_user(
                        client, session_id, user_id
                    ):
                        warning = "⚠️ 현재 세션에 접근할 수 없습니다."
                        placeholder.warning(warning)
                        final_answer = warning
                    else:
                        embeddings = get_embeddings(api_key)
                        docs = retrieve_documents(
                            client, embeddings, user_query, session_id, k=10
                        )
                        if not docs and not st.session_state.has_vectors:
                            warning = (
                                "⚠️ RAG를 사용하려면 먼저 PDF를 업로드하고 "
                                "'파일 처리하기'를 눌러 주세요."
                            )
                            placeholder.warning(warning)
                            final_answer = warning
                        else:
                            final_answer = generate_rag_answer(
                                llm=llm,
                                user_query=user_query,
                                docs=docs,
                                conversation_memory=st.session_state.conversation_memory,
                                placeholder=placeholder,
                            )
            else:
                final_answer = generate_direct_llm_answer(
                    llm=llm,
                    user_query=user_query,
                    conversation_memory=st.session_state.conversation_memory,
                    placeholder=placeholder,
                )

            st.session_state.chat_history.append(
                {"role": "assistant", "content": final_answer}
            )
            update_conversation_memory(
                user_query, final_answer, st.session_state.conversation_memory
            )

            if client is not None:
                auto_save_session(client, user_id, api_key)

        except Exception as exc:
            LOGGER.error("답변 생성 중 오류: %s", exc)
            friendly = "답변 생성 중 오류가 발생했습니다. 잠시 후 다시 시도해 주세요."
            st.session_state.chat_history.append(
                {"role": "assistant", "content": friendly}
            )
            update_conversation_memory(
                user_query, friendly, st.session_state.conversation_memory
            )
            placeholder.error(friendly)


def main() -> None:
    st.set_page_config(
        page_title="ENA RAG 챗봇",
        page_icon="📚",
        layout="wide",
    )
    inject_custom_css()
    init_session_state()
    render_header()

    config = load_runtime_config()
    missing = missing_keys_message(config)
    if missing:
        st.warning(
            "다음 환경변수가 없습니다: "
            + ", ".join(missing)
            + f"\n\n로컬은 `.env` (`{ENV_PATH}`), "
            "Streamlit Cloud는 `st.secrets`에 키를 설정하세요."
        )

    client = get_supabase_client(config)

    if not st.session_state.auth_user:
        render_auth_page(client)
        return

    render_sidebar(client, config)
    render_chat_history()

    user_query = st.chat_input("메시지를 입력하세요...")
    if user_query:
        handle_user_input(user_query, client, config)


if __name__ == "__main__":
    main()
