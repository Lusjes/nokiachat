#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Nokia 3210 4G (Series 30+) LLM 聊天服务
=======================================
设计依据（真机取证 + 平台调研，详见 docs/可行性分析报告.md）：

  * 目标浏览器很可能不执行 JavaScript  -> 100% 服务端渲染，页面里没有一行 JS
  * 屏幕 240x320、T9 键盘              -> 极简骨架，只用 p / br / b / a / hr / form
  * 4G 流量、64MB 内存                 -> 单页 < 4KB，不引用任何外部资源
  * 怀疑/确认不支持 POST 表单           -> 优先走 GET 查询串提交
  * LLM 首字节可能 2~30s               -> "提交即返回 + meta refresh 轮询"，规避浏览器超时
  * 长回答在 2.4 寸屏上没法看           -> 服务端按 240 字左右分页

用法
----
    LLM_KEY=sk-xxx python3 server.py              # 真实调用（OpenAI 兼容，默认 DeepSeek）
    LLM_MOCK=1 python3 server.py                  # 没有 key 也能本地联调
    ACCESS_PIN=1234 python3 server.py             # 加一道口令，防止公网被白嫖
    PORT=8080 HOST=0.0.0.0 python3 server.py

端点
----
    GET  /                       首页：输入框 + 最近对话
    GET  /ask?q=...              提交问题 -> "思考中"页（meta refresh 轮询）
    GET  /w?id=...               轮询结果；未完成继续刷新，完成则 303 跳转结果页
    GET  /r?id=...&p=2           分页阅读长回答
    GET  /new                    开新会话
    GET  /probe                  浏览器能力探测器（UA / JS / HTTP 版本 / cookie / POST）
    GET  /probe/land             探测器落点页
    GET  /log                    查看最近的访问日志（排查用，建议加 pin）

零第三方依赖，Python 3.8+ 标准库即可运行。
"""

import html
import json
import os
import re
import secrets
import shutil
import subprocess
import base64
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# ============================== 配置 ==============================
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8080"))

LLM_BASE = os.environ.get("LLM_BASE", "https://api.deepseek.com").rstrip("/")
LLM_KEY = os.environ.get("LLM_KEY", "").strip()
# 也支持把 key 放进 app/llm.key（一行），避免把 key 写进命令行/聊天记录
_key_file = os.environ.get(
    "LLM_KEY_FILE",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "llm.key"),
)
if not LLM_KEY and os.path.isfile(_key_file):
    try:
        with open(_key_file, "r", encoding="utf-8") as _f:
            LLM_KEY = _f.read().strip()
    except OSError:
        pass
LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-flash")
# DeepSeek 省略 thinking 时默认开启思考：成本/延迟会涨 5~10 倍，功能机场景必须关掉。
LLM_THINKING = os.environ.get("LLM_THINKING", "0").strip() not in ("0", "false", "False", "")
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "500"))
LLM_MAX_TOKENS_THINK = int(os.environ.get("LLM_MAX_TOKENS_THINK", "3000"))
LLM_TIMEOUT = int(os.environ.get("LLM_TIMEOUT", "120"))
LLM_MOCK = os.environ.get("LLM_MOCK", "").strip() not in ("", "0", "false", "False")
# 统一走 DeepSeek 官方 API：图片理解用同一个 chat/completions，语音识别用 tools/asr
ASR_URL = os.environ.get("ASR_URL", "https://api.deepseek.com/v1/tools/asr")
VISION_MODEL = os.environ.get("VISION_MODEL", "deepseek-flash")
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
MAX_UPLOAD = int(os.environ.get("MAX_UPLOAD", str(8 * 1024 * 1024)))

ACCESS_PIN = os.environ.get("ACCESS_PIN", "").strip()
HISTORY_TURNS = int(os.environ.get("HISTORY_TURNS", "60"))
HISTORY_CHARS = int(os.environ.get("HISTORY_CHARS", "12000"))
PAGE_CHARS = int(os.environ.get("PAGE_CHARS", "200"))
WRAP = os.environ.get("WRAP", "1").strip() not in ("0", "false", "False")
WRAP_AT = float(os.environ.get("WRAP_AT", "18"))
JOB_TIMEOUT = int(os.environ.get("JOB_TIMEOUT", "180"))
# /ask 同步等这么久（秒）：这段时间内答完就直接 303 到结果页，不需要中间刷新页。
# 只有当 AI 超过这个时间还没答完，才退回“思考中”页（带手动/自动刷新兜底）。
ASK_WAIT = float(os.environ.get("ASK_WAIT", "25"))
ASK_WAIT_THINK = float(os.environ.get("ASK_WAIT_THINK", "40"))

SYSTEM_PROMPT = os.environ.get(
    "SYSTEM_PROMPT",
    "你是一个运行在老式诺基亚功能机上的助手，屏幕只有 240x320，用户用 T9 键盘打字。"
    "请用简体中文回答：先给结论，尽量精炼（默认 120 字以内），必要时用 1. 2. 3. 分点，"
    "不要使用 Markdown 表格、代码块、表情符号或长篇铺垫。"
    "也不要用 LaTeX 或 Markdown 排版：禁止 **、#、```、\\( \\)、\\[ \\]、\\frac 等写法；"
    "数学式子直接用普通字符，如 x^2、√、×、÷、≤、≥、分数写成 a/b，一行一个式子。",
)

_here = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.environ.get("LOG_PATH", os.path.join(_here, "visit.log"))
UPLOAD_DIR = os.environ.get("UPLOAD_DIR", os.path.join(_here, "uploads"))
GIT_ROOT = os.environ.get("GIT_ROOT", os.path.join(_here, "..", "git"))

# 思考档位（DeepSeek reasoning_effort）：off / low / high / max
THINK_LEVELS = ("off", "low", "high", "max")
THINK_MAX_TOKENS = {"low": 1500, "high": 3000, "max": 6000}
THINK_ASK_WAIT = {"low": 35.0, "high": 50.0, "max": 70.0}
THINK_NAMES = {"off": "关（快）", "low": "low（轻）", "high": "high（深）", "max": "max（最强）"}


def normalize_think(v):
    """把各种写法归一为 off/low/high/max。"""
    if isinstance(v, bool):
        return "high" if v else "off"
    s = str(v or "").strip().lower()
    if s in ("low", "high", "max"):
        return s
    if s in ("1", "on", "true", "yes"):
        return "high"
    return "off"


_LATEX_SYMBOLS = [
    ("\\times", "×"), ("\\div", "÷"), ("\\cdot", "·"), ("\\pm", "±"),
    ("\\leq", "≤"), ("\\le", "≤"), ("\\geq", "≥"), ("\\ge", "≥"),
    ("\\neq", "≠"), ("\\ne", "≠"), ("\\approx", "≈"), ("\\equiv", "≡"),
    ("\\infty", "∞"), ("\\pi", "π"), ("\\alpha", "α"), ("\\beta", "β"),
    ("\\theta", "θ"), ("\\rightarrow", "→"), ("\\Rightarrow", "⇒"),
    ("\\because", "∵"), ("\\therefore", "∴"), ("\\angle", "∠"),
    ("\\triangle", "△"), ("\\circ", "°"), ("\\degree", "°"),
]


def plainify(text):
    """把模型偶尔输出的 Markdown / LaTeX 洗成纯文本，适合 240x320 功能机显示。"""
    if not text:
        return text
    t = str(text)
    t = t.replace("```", "").replace("**", "").replace("$$", "").replace("$", "")
    t = t.replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
    t = t.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    # 先去掉这些“前缀命令”，避免 \left 被 \le 规则误伤成 ≤ft
    for pre in ("\\left", "\\right", "\\bigl", "\\bigr", "\\Bigl", "\\Bigr",
                "\\big", "\\Big", "\\quad", "\\qquad", "\\displaystyle"):
        t = t.replace(pre, "")
    t = t.replace("\\,", " ").replace("\\;", " ").replace("\\!", "")
    t = re.sub(r"__([^_\n]+)__", r"\1", t)
    # Markdown 标题 / 表格分隔行 / 链接语法 / 行首列表符
    t = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", t)
    t = re.sub(r"(?m)^\s*\|?[\s:\-|]+\|?\s*$", "", t)
    t = re.sub(r"\[([^\]\n]+)\]\((https?://[^)\s]+)\)", r"\1", t)
    t = re.sub(r"(?m)^\s*[-*+]\s+", "· ", t)
    t = t.replace("|", " ")
    for _ in range(3):
        t = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", t)
    t = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"√(\1)", t)
    t = re.sub(r"\\text\{([^{}]*)\}", r"\1", t)
    t = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", t)
    for a, b in _LATEX_SYMBOLS:
        t = t.replace(a, b)
    t = re.sub(r"\\begin\{[a-zA-Z*]+\}", "", t)
    t = re.sub(r"\\end\{[a-zA-Z*]+\}", "", t)
    t = t.replace("\\\\", "；")
    t = t.replace("\\{", "{").replace("\\}", "}")
    t = re.sub(r"\\[a-zA-Z]+", "", t)
    t = re.sub(r"\^\{([^{}]*)\}", r"^\1", t)
    t = re.sub(r"_\{([^{}]*)\}", r"_\1", t)
    t = t.replace("{", "").replace("}", "")
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


LOCK = threading.Lock()
SESSIONS = {}   # sid  -> {"history": [(q, a), ...], "created": ts}
JOBS = {}       # jid  -> {"q", "sid", "status", "answer", "error", "created", "elapsed"}
LOG_RING = []   # 最近 200 条访问日志，供 /log 页面查看

# ============================ 文本工具 ============================
BREAK_CHARS = "，。；：！？、,.;:!?）)】」》 "


def h(s):
    """HTML 转义（不转义引号，页面里没有属性注入风险）。"""
    return html.escape(str(s), quote=True)


def _w(ch):
    """近似显示宽度：ASCII 记 0.5，中日韩等宽字符记 1。"""
    return 0.5 if ord(ch) < 0x2E80 else 1.0


def wrap_text(text, width=WRAP_AT):
    """按显示宽度硬换行（在标点处优先断行），避免窄屏横向溢出。

    功能机浏览器对 CJK 换行的支持不一定可靠；服务端插入 <br> 最稳。
    """
    if not WRAP:
        return text
    out = []
    for para in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        para = para.strip()
        if not para:
            out.append("")
            continue
        cur, curw = "", 0.0
        for ch in para:
            w = _w(ch)
            if curw + w > width and cur:
                cut = -1
                for i in range(len(cur) - 1, max(-1, len(cur) - 8), -1):
                    if cur[i] in BREAK_CHARS:
                        cut = i + 1
                        break
                if cut > 0:
                    out.append(cur[:cut])
                    cur = cur[cut:]
                    curw = sum(_w(c) for c in cur)
                else:
                    out.append(cur)
                    cur, curw = "", 0.0
            cur += ch
            curw += w
        if cur:
            out.append(cur)
    return "\n".join(out)


def render_answer(text):
    """把纯文本回答渲染成 <br> 分隔的 HTML（保留段落空行）。"""
    t = wrap_text(text)
    parts = []
    for line in t.split("\n"):
        parts.append(h(line) if line.strip() else "&nbsp;")
    return "<br>".join(parts)


def split_pages(text, limit=PAGE_CHARS):
    """按段落/句子语义分页。

    240x320 一屏约 200~260 字，所以每页控制在 200 字左右，且尽量不把一句话劈开。
    """
    text = (text or "").strip()
    if not text:
        return [""]
    paras = [x.strip() for x in re.split(r"\n+", text) if x.strip()]
    pages, cur = [], ""
    for para in paras:
        if len(cur) + len(para) + 1 <= limit:
            cur = (cur + "\n" + para) if cur else para
            continue
        if cur:
            pages.append(cur)
            cur = ""
        if len(para) <= limit:
            cur = para
            continue
        buf = ""
        for sent in re.split(r"(?<=[。！？；!?;])", para):
            if not sent:
                continue
            if len(buf) + len(sent) <= limit:
                buf += sent
            else:
                if buf:
                    pages.append(buf)
                buf = sent
        if buf:
            cur = buf
    if cur:
        pages.append(cur)
    return pages or [""]


def now():
    return time.time()


def parse_multipart(raw, boundary):
    """极简 multipart/form-data 解析：返回 [(字段名, 文件名, 内容字节), ...]。

    只用于探测/收小文件（录音 AMR、照片 JPEG），不做严谨的 RFC 实现。
    """
    out = []
    if not boundary:
        return out
    delim = b"--" + boundary.encode("utf-8")
    for part in raw.split(delim):
        if not part or part.startswith(b"--"):
            continue
        part = part.lstrip(b"\r\n")
        if b"\r\n\r\n" not in part:
            continue
        head, _, body = part.partition(b"\r\n\r\n")
        if body.endswith(b"\r\n"):
            body = body[:-2]
        name = ""
        filename = ""
        m = re.search(rb'name="([^"]*)"', head)
        if m:
            name = m.group(1).decode("utf-8", "replace")
        m = re.search(rb'filename="([^"]*)"', head)
        if m:
            filename = m.group(1).decode("utf-8", "replace")
        out.append((name, filename, body))
    return out


def sniff_kind(data):
    """按 magic bytes 判断文件类型，用来验证上传内容没有被代理破坏。"""
    if data[:6] in (b"#!AMR\n",):
        return "AMR 录音"
    if data[:9] == b"#!AMR-WB\n":
        return "AMR-WB 录音"
    if data[:2] == b"\xff\xd8":
        return "JPEG 照片"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG 图片"
    if data[:4] == b"\x00\x00\x00\x18ftyp" or data[4:8] == b"ftyp":
        return "3GP/MP4 视频"
    return "未知"


def classify_upload(data):
    """返回 (kind, ext, mime)；kind 取 image / audio / unknown。"""
    if data[:2] == b"\xff\xd8":
        return "image", "jpg", "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image", "png", "image/png"
    if data[:4] == b"GIF8":
        return "image", "gif", "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image", "webp", "image/webp"
    if data[:6] == b"#!AMR\n" or data[:9] == b"#!AMR-WB\n":
        return "audio", "amr", "audio/amr"
    if data[4:8] == b"ftyp":
        return "audio", "3gp", "video/3gpp"
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio", "wav", "audio/wav"
    if data[:4] == b"OggS":
        return "audio", "ogg", "audio/ogg"
    return "unknown", "bin", "application/octet-stream"


def convert_to_wav(data, ext):
    """AMR/3GP → 16kHz 单声道 16-bit PCM WAV（DeepSeek ASR 只吃 WAV/Opus）。"""
    if ext in ("wav", "ogg"):
        return data  # ASR 直接支持这两种
    exe = shutil.which(FFMPEG) or (FFMPEG if os.path.isfile(FFMPEG) else None)
    if not exe:
        raise RuntimeError(
            "服务器没装 ffmpeg，无法把 AMR/3GP 转成 WAV。"
            "Debian/Ubuntu 上执行 apt install -y ffmpeg 即可。"
        )
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "in." + ext)
        dst = os.path.join(td, "out.wav")
        with open(src, "wb") as f:
            f.write(data)
        cmd = [exe, "-y", "-v", "error", "-i", src,
               "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", dst]
        try:
            p = subprocess.run(cmd, capture_output=True, timeout=120)
        except subprocess.TimeoutExpired:
            raise RuntimeError("音频转码超时")
        if p.returncode != 0 or not os.path.exists(dst):
            err = p.stderr.decode("utf-8", "replace")[:300]
            raise RuntimeError(
                "音频转码失败（手机录音可能不是标准 AMR）：%s\n"
                "退路：用手机“录像”拍一段带声音的视频（3GP）再传。" % err
            )
        with open(dst, "rb") as f:
            return f.read()


def call_vision(image_bytes, mime, question, thinking="off", web=False):
    """DeepSeek 图像理解（同一 chat/completions，content 用块数组）。返回 (text, raw_message)。"""
    level = normalize_think(thinking)
    if LLM_MOCK:
        time.sleep(1.0)
        t = ("（模拟视觉回答）我看到的是一张图片，看起来像是您用诺基亚 3210 拍的。"
             "真实模式下这里是 DeepSeek 图像理解的回复。")
        return t, {"role": "assistant", "content": t}
    if not LLM_KEY:
        raise RuntimeError("未配置 LLM_KEY，且未开启 LLM_MOCK")
    b64 = base64.b64encode(image_bytes).decode("ascii")
    body = {
        "model": VISION_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": question},
                {"type": "image_url",
                 "image_url": {"url": "data:%s;base64,%s" % (mime, b64)}},
            ]},
        ],
        "stream": False,
        "max_tokens": THINK_MAX_TOKENS.get(level, LLM_MAX_TOKENS),
        "thinking": {"type": "enabled" if level != "off" else "disabled"},
    }
    if level != "off":
        body["reasoning_effort"] = level
    if web:
        body["tools"] = [{"type": "deepseek_web_search"}, {"type": "deepseek_read_url"}]
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        LLM_BASE + "/chat/completions", data=payload,
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + LLM_KEY,
                 "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=LLM_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        raise RuntimeError("视觉 API HTTP %s: %s"
                           % (e.code, e.read().decode("utf-8", "replace")[:300]))
    except urllib.error.URLError as e:
        raise RuntimeError("视觉 API 网络错误: %s" % e.reason)
    try:
        msg = data["choices"][0]["message"] or {}
        text = (msg.get("content") or "").strip() or "（模型返回了空内容）"
        return plainify(text), msg
    except (KeyError, IndexError, TypeError):
        raise RuntimeError("视觉 API 返回格式异常: %s" % json.dumps(data)[:300])


def call_asr(wav_bytes):
    """DeepSeek 语音识别：POST /v1/tools/asr，multipart 的 file 字段。"""
    if LLM_MOCK:
        time.sleep(0.8)
        return "今天天气怎么样"
    if not LLM_KEY:
        raise RuntimeError("未配置 LLM_KEY，且未开启 LLM_MOCK")
    boundary = "----nokiachat" + secrets.token_hex(8)
    body = (
        ("--%s\r\nContent-Disposition: form-data; name=\"file\"; "
         "filename=\"speech.wav\"\r\nContent-Type: audio/wav\r\n\r\n" % boundary).encode("utf-8")
        + wav_bytes
        + ("\r\n--%s--\r\n" % boundary).encode("utf-8")
    )
    req = urllib.request.Request(
        ASR_URL, data=body,
        headers={"Content-Type": "multipart/form-data; boundary=" + boundary,
                 "Content-Length": str(len(body)),
                 "Authorization": "Bearer " + LLM_KEY},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        raise RuntimeError("语音识别 HTTP %s: %s"
                           % (e.code, e.read().decode("utf-8", "replace")[:300]))
    except urllib.error.URLError as e:
        raise RuntimeError("语音识别网络错误: %s" % e.reason)
    return (data.get("text") or "").strip()


# ============================== 日志 ==============================
def log_request(handler, extra=""):
    ua = handler.headers.get("User-Agent", "-")
    proto = handler.request_version
    xff = handler.headers.get("X-Forwarded-For", "")
    ip = xff.split(",")[0].strip() if xff else handler.client_address[0]
    line = "%s\t%s\t%s\t%s\t%s\t%s\t%s" % (
        time.strftime("%Y-%m-%d %H:%M:%S"), ip, proto,
        handler.command, handler.path, ua, extra,
    )
    with LOCK:
        LOG_RING.append(line)
        if len(LOG_RING) > 200:
            del LOG_RING[:50]
    try:
        with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as f:
            f.write(line + "\n")
    except OSError:
        pass
    print(line, flush=True)


# ============================== LLM ===============================
def call_llm(messages, thinking="off", web=False):
    """调用 Chat Completions（非流式）。返回 (text, raw_message)。"""
    level = normalize_think(thinking)
    if LLM_MOCK:
        time.sleep(1.2)
        t = (
            "（模拟回答）你好，我是跑在诺基亚 3210 上的 AI 助手。"
            "这条回答由本地 mock 生成，用来验证整条链路：手机浏览器 → 服务端 → LLM → 分页渲染。"
            "真实模式下，这里就是 DeepSeek 等模型的回复，长度通常比这条更长，所以需要确认分页是否正常。"
            "1. 输入框可以打字，中文走 T9 拼音输入；"
            "2. 提交后会先看到“思考中”，页面自己刷新，不需要按键；"
            "3. 回答超过一屏会被切成若干页，底部有“下一页”链接；"
            "4. 想换话题就点首页的“清空对话”，这样上下文不会一直变长；"
            "5. 如果网络断了会显示“出错了”，并给一个“重问一次”的链接；"
            "6. 所有页面都是纯 HTML，不依赖 JavaScript，也不加载任何图片和外部 CSS。"
            "这段文字故意写长，用来把回答撑到两页以上，验证分页与翻页链接是否工作。"
        )
        return t, {"role": "assistant", "content": t}

    if not LLM_KEY:
        raise RuntimeError("未配置 LLM_KEY，且未开启 LLM_MOCK")

    body = {
        "model": LLM_MODEL,
        "messages": messages,
        "stream": False,
        "temperature": 0.7,
        "max_tokens": THINK_MAX_TOKENS.get(level, LLM_MAX_TOKENS),
        "thinking": {"type": "enabled" if level != "off" else "disabled"},
    }
    if level != "off":
        body["reasoning_effort"] = level
    if web:
        body["tools"] = [{"type": "deepseek_web_search"}, {"type": "deepseek_read_url"}]
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        LLM_BASE + "/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + LLM_KEY,
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=LLM_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        raise RuntimeError("LLM HTTP %s: %s" % (e.code, detail))
    except urllib.error.URLError as e:
        raise RuntimeError("LLM 网络错误: %s" % e.reason)

    try:
        choice = data["choices"][0]
        msg = choice.get("message") or {}
        text = (msg.get("content") or "").strip()
        if not text:
            text = "（模型返回了空内容）"
        if choice.get("finish_reason") == "length":
            text += "\n……（回答达到长度上限，已截断）"
        # 联网引用：annotations → 来源列表
        urls = []
        for ann in (msg.get("annotations") or []):
            if isinstance(ann, dict):
                u = (ann.get("url_citation") or {}).get("url") or ann.get("url") or ""
                if u and u not in urls:
                    urls.append(u)
        if urls:
            text += "\n\n来源：" + "  ".join(urls[:3])
        return plainify(text), msg
    except (KeyError, IndexError, TypeError):
        raise RuntimeError("LLM 返回格式异常: %s" % json.dumps(data)[:300])


def select_history(sid, q=""):
    """从最新往回挑历史：受 HISTORY_TURNS 轮 + HISTORY_CHARS 字预算双重限制。

    历史条目形如 {"q","a","raw","think","web"}；返回 (chosen_turns, total_rounds, used_chars)。
    """
    with LOCK:
        hist = list(SESSIONS.get(sid, {}).get("history", []))
    qlen = len(q or "")
    budget = max(0, HISTORY_CHARS - len(SYSTEM_PROMPT) - qlen)
    chosen = []
    used = 0
    for turn in reversed(hist):
        if len(chosen) >= HISTORY_TURNS:
            break
        cost = len(turn["q"]) + len(turn["a"])
        if chosen and used + cost > budget:
            break
        chosen.append(turn)
        used += cost
    chosen.reverse()
    return chosen, len(hist), used


def session_think(sid):
    """该会话的思考档位：off/low/high/max（默认 off）。"""
    with LOCK:
        return normalize_think(SESSIONS.get(sid, {}).get("think", "off"))


def session_web(sid):
    """该会话是否开启联网搜索工具。"""
    with LOCK:
        return bool(SESSIONS.get(sid, {}).get("web", False))


def build_messages(sid, q):
    """拼带历史的多轮消息（按轮数 + 字数预算裁剪）。

    历史 assistant 消息优先用 API 返回的 raw message 原样回传
    （含 reasoning_content / annotations / server_tool_calls）：
    联网或 思考+工具 时 DeepSeek 要求如此，否则会 400 或丢失检索上下文。
    """
    chosen, _, _ = select_history(sid, q)
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in chosen:
        msgs.append({"role": "user", "content": turn["q"]})
        raw = turn.get("raw")
        if isinstance(raw, dict) and raw.get("role") == "assistant":
            am = {"role": "assistant", "content": raw.get("content") or turn["a"]}
            for k in ("reasoning_content", "annotations", "server_tool_calls", "tool_calls"):
                v = raw.get(k)
                if v is not None:
                    am[k] = v
            msgs.append(am)
        else:
            msgs.append({"role": "assistant", "content": turn["a"]})
    msgs.append({"role": "user", "content": q})
    return msgs


def run_job(jid):
    """后台线程执行一次任务：文字提问 / 图片理解 / 语音转写后提问。"""
    with LOCK:
        job = JOBS.get(jid)
    if not job:
        return
    sid = job["sid"]
    kind = job.get("kind", "text")
    q = job["q"]
    question = (job.get("question") or "").strip()
    think = normalize_think(job.get("think"))
    web = bool(job.get("web"))

    started = time.time()
    try:
        raw = None
        if kind == "image":
            answer, raw = call_vision(job["data"], job["mime"],
                                      question or "请用中文简短描述这张图片的内容。",
                                      thinking=think, web=web)
        elif kind == "audio":
            wav = convert_to_wav(job["data"], job["ext"])
            transcript = call_asr(wav)
            if not transcript:
                raise RuntimeError("没有识别出语音内容（录音太短或太吵？）")
            prompt = transcript if not question else (
                transcript + "\n\n（请回答我的问题：" + question + "）")
            with LOCK:
                job["transcript"] = transcript
                job["q"] = transcript
            answer, raw = call_llm(build_messages(sid, prompt), thinking=think, web=web)
        else:
            answer, raw = call_llm(build_messages(sid, q), thinking=think, web=web)

        with LOCK:  # 注意：threading.Lock 不可重入，这里只能有一层
            job.update(status="done", answer=answer, elapsed=round(time.time() - started, 1))
            sess = SESSIONS.setdefault(sid, {"history": [], "created": now()})
            sess["history"].append({"q": job["q"], "a": answer, "raw": raw,
                                    "think": think, "web": web})
            if len(sess["history"]) > 120:
                del sess["history"][:-120]
            job.pop("data", None)  # 用完即弃，不长期占内存
    except Exception as e:  # noqa: BLE001 - 任何异常都要落给用户看
        with LOCK:
            job.update(status="error", error=str(e), elapsed=round(time.time() - started, 1))
            job.pop("data", None)


# ============================ 页面骨架 ============================
# 轻量样式：纯 CSS 约 0.8KB，无图片、无 JS、无外部资源（不增加内存负担）。
PAGE_CSS = (
    "body{font-family:sans-serif;font-size:16px;line-height:1.5;margin:8px;background:#f4f4f4;color:#222}"
    "a{color:#0a58ca}"
    "h1{font-size:20px;margin:4px 0}"
    "h2{font-size:16px;margin:10px 0 4px}"
    "p{margin:6px 0}"
    "hr{border:0;border-top:1px solid #ccc;margin:8px 0}"
    ".card{background:#fff;border:1px solid #ccc;padding:8px;margin:8px 0}"
    ".me{color:#555;font-size:14px;margin:2px 0}"
    ".ai{background:#fff;border-left:4px solid #2a8a5a;padding:6px 8px;margin:6px 0}"
    ".btn{display:inline-block;padding:5px 10px;margin:3px 4px 3px 0;border:1px solid #888;background:#fff;color:#222}"
    ".small{font-size:13px;color:#666}"
    ".inp{width:90%;font-size:16px;padding:4px;border:1px solid #888}"
    ".sub{font-size:16px;padding:6px 16px}"
)


def page(title, body, head_extra=""):
    return (
        "<html><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        "<title>%s</title><style type=\"text/css\">%s</style>%s</head>"
        "<body>%s</body></html>"
        % (h(title), PAGE_CSS, head_extra, body)
    ).encode("utf-8")


def u(path, sid=None, **params):
    """拼 URL，统一带上会话 token（兜底：万一 cookie 不可用）。"""
    q = dict(params)
    if sid:
        q["c"] = sid
    qs = urllib.parse.urlencode({k: v for k, v in q.items() if v not in (None, "")})
    return path + ("?" + qs if qs else "")


# ============================== 处理器 ============================
class Handler(BaseHTTPRequestHandler):
    server_version = "NokiaChat/1.0"
    protocol_version = "HTTP/1.1"

    # ---------- 基础设施 ----------
    def send_html(self, payload, status=200, cookie=None):
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        if cookie:
            for c in cookie:
                self.send_header("Set-Cookie", c)
        self.end_headers()
        self.wfile.write(payload)

    def redirect(self, location, cookie=None, status=303):
        self.send_response(status)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        if cookie:
            for c in cookie:
                self.send_header("Set-Cookie", c)
        self.end_headers()

    def cookies(self):
        raw = self.headers.get("Cookie", "")
        jar = SimpleCookie()
        try:
            jar.load(raw)
        except Exception:  # noqa: BLE001
            pass
        return {k: v.value for k, v in jar.items()}

    def session_id(self, qs):
        sid = (qs.get("c", [""])[0] or "").strip()
        if sid:
            return sid, False
        sid = self.cookies().get("sid", "")
        if sid:
            return sid, False
        return secrets.token_urlsafe(5), True

    def pin_ok(self, qs):
        if not ACCESS_PIN:
            return True
        if (qs.get("pin", [""])[0]) == ACCESS_PIN:
            return True
        return self.cookies().get("pin") == ACCESS_PIN

    # ---------- 路由 ----------
    def parse_request(self):
        """容忍老浏览器把未编码的 UTF-8 中文直接放进 URL。

        Dorado WAP-Browser 提交 GET 表单时不做百分号编码；http.server 按
        iso-8859-1 解析请求行会把中文字节当成非法字符/空白 → 400。
        这里先把请求行按 UTF-8 解出来，把路径重新 quote 再交给父类。
        """
        try:
            line = self.raw_requestline.decode("utf-8")
            if any(ord(c) > 127 for c in line):
                words = line.split(" ")
                if len(words) >= 2:
                    path = urllib.parse.quote(words[1], safe="/:?&=%+@~,;!$'()*[]-._")
                    self.raw_requestline = (" ".join([words[0], path] + words[2:])).encode("utf-8")
        except UnicodeDecodeError:
            pass
        return super().parse_request()

    def serve_git(self, rawpath):
        """git dumb HTTP：把 GIT_ROOT 下的裸仓库当静态文件发给 Render 拉取。"""
        rel = urllib.parse.unquote(rawpath[len("/git/"):])
        parts = [p for p in rel.split("/") if p and p not in (".", "..")]
        fp = os.path.join(GIT_ROOT, *parts)
        if not os.path.isfile(fp):
            return self.send_html(page("404", "<p>not found</p>"), status=404)
        with open(fp, "rb") as f:
            data = f.read()
        ctype = "application/octet-stream"
        joined = "/".join(parts)
        if parts and parts[-1] in ("HEAD", "config", "description") or "/info/" in "/" + joined:
            ctype = "text/plain; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        log_request(self, "")
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
        path = parsed.path.rstrip("/") or "/"

        if path == "/probe" or path.startswith("/probe/"):
            return self.handle_probe(path, qs)

        if path == "/healthz":
            return self.send_html(b"ok")

        if path.startswith("/git/"):
            return self.serve_git(parsed.path)

        if not self.pin_ok(qs):
            return self.send_html(page(
                "口令",
                "<p><b>需要访问口令</b></p>"
                "<form action=\"/\" method=\"get\">"
                "<p>口令：<input type=\"text\" name=\"pin\" size=\"10\"></p>"
                "<p><input type=\"submit\" value=\"进入\"></p></form>",
            ))

        sid, fresh = self.session_id(qs)
        setc = ["sid=%s; Path=/; Max-Age=2592000" % sid] if fresh else None
        if fresh and "c" not in qs:
            # 没有 cookie 也没有 URL token 的首次访问：跳一次，把 token 写进 URL
            return self.redirect(u("/", sid), cookie=setc)

        if path == "/":
            return self.send_html(self.view_home(sid), cookie=setc)
        if path == "/upload":
            return self.send_html(self.view_upload(sid, (qs.get("mode", ["voice"])[0] or "voice")), cookie=setc)
        if path == "/ask":
            out = self.view_ask(sid, qs)
            if out is None:
                return  # view_ask 已自行发送 303（快答路径），不能再 send_html(None)
            return self.send_html(out, cookie=setc)
        if path == "/w":
            return self.view_wait(sid, qs)
        if path == "/r":
            return self.send_html(self.view_answer(sid, qs), cookie=setc)
        if path == "/history":
            return self.send_html(self.view_history(sid), cookie=setc)
        if path == "/context":
            return self.send_html(self.view_context(sid), cookie=setc)
        if path == "/set":
            with LOCK:
                sess = SESSIONS.setdefault(sid, {"history": [], "created": now()})
                if "think" in qs:
                    sess["think"] = normalize_think(qs.get("think", [""])[0])
                if "web" in qs:
                    sess["web"] = (qs.get("web", [""])[0] or "").strip().lower() in (
                        "1", "on", "true", "yes")
            return self.redirect(u("/", sid), cookie=setc)
        if path == "/new":
            with LOCK:
                SESSIONS[sid] = {"history": [], "created": now()}
            return self.redirect(u("/", sid), cookie=setc)
        if path == "/log":
            rows = "<br>".join(h(x) for x in LOG_RING[-40:]) or "(空)"
            return self.send_html(page("访问日志", "<p><b>最近访问</b></p><p>%s</p>" % rows))
        return self.send_html(page("404", "<p>没有这个页面。</p><p><a href=\"%s\">回首页</a></p>"
                                   % u("/", sid)), status=404)

    def do_POST(self):
        log_request(self, "POST")
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path.rstrip("/") == "/upload":
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return self.send_html(page("出错", "<p>没收到文件。</p>"))
            if length > MAX_UPLOAD:
                return self.send_html(page(
                    "出错", "<p>文件太大（上限 %d MB）。</p>" % (MAX_UPLOAD // 1048576)))
            raw = self.rfile.read(length)
            ctype = self.headers.get("Content-Type", "")
            mb = re.search(r'boundary="?([^";]+)"?', ctype)
            fields = parse_multipart(raw, mb.group(1).strip() if mb else "")
            data, question, sid_in = b"", "", ""
            for name, filename, part in fields:
                if filename and part:
                    data = part
                elif name == "q":
                    question = part.decode("utf-8", "replace").strip()[:120]
                elif name == "c":
                    sid_in = part.decode("utf-8", "replace").strip()
            sid = sid_in or self.cookies().get("sid") or secrets.token_urlsafe(5)
            if not data:
                return self.send_html(page(
                    "出错", "<p>没读到文件内容。</p><p><a href=\"%s\">重试</a></p>"
                    % u("/upload", sid)))
            kind, ext, mime = classify_upload(data)
            if kind == "unknown":
                return self.send_html(page(
                    "不支持", "<p>只支持图片（JPEG/PNG/GIF/WebP）、录音（AMR）、"
                    "视频（3GP）、WAV/Ogg。</p><p><a href=\"%s\">重试</a></p>"
                    % u("/upload", sid)))
            jid = secrets.token_urlsafe(6)
            shown_q = question or ("语音消息" if kind == "audio" else "图片")
            think = session_think(sid)
            web = session_web(sid)
            with LOCK:
                JOBS[jid] = {"q": shown_q, "question": question, "sid": sid,
                             "kind": kind, "data": data,
                             "ext": ext, "mime": mime, "status": "running",
                             "answer": "", "error": "", "created": now(), "transcript": "",
                             "think": think, "web": web}
                SESSIONS.setdefault(sid, {"history": [], "created": now()})
            threading.Thread(target=run_job, args=(jid,), daemon=True).start()
            return self.redirect(u("/w", sid, id=jid))
        if parsed.path.rstrip("/") == "/probe/upload":
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(min(length, 2 * 1024 * 1024)) if length > 0 else b""
            ctype = self.headers.get("Content-Type", "")
            boundary = ""
            m = re.search(r'boundary="?([^";]+)"?', ctype)
            if m:
                boundary = m.group(1).strip()
            fields = parse_multipart(raw, boundary)
            saved, fn, note, size, kind = "", "", "", 0, "-"
            for name, filename, data in fields:
                if name == "note":
                    note = data.decode("utf-8", "replace")[:100]
                if filename and data:
                    fn = filename or ("upload.bin")
                    size = len(data)
                    kind = sniff_kind(data)
                    try:
                        os.makedirs(UPLOAD_DIR, exist_ok=True)
                        safe = re.sub(r"[^0-9A-Za-z._-]", "_", fn)[:60] or "upload.bin"
                        saved = os.path.join(
                            UPLOAD_DIR,
                            "%s_%s" % (time.strftime("%Y%m%d_%H%M%S"), safe),
                        )
                        with open(saved, "wb") as f:
                            f.write(data)
                    except OSError as e:
                        saved = "保存失败: %s" % e
            feats = self.headers.get("X-OperaMini-Features", "-")
            ua = self.headers.get("User-Agent", "-")
            try:
                with open(os.path.join(_here, "probe_headers.log"), "a", encoding="utf-8") as hf:
                    hf.write("%s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"),
                                          json.dumps(dict(self.headers), ensure_ascii=False)))
            except OSError:
                pass
            body = (
                "<p><b>上传测试结果</b></p>"
                "<p><b>结论：%s</b></p>"
                "<p>文件名：%s</p>"
                "<p>收到字节数：%d</p>"
                "<p>文件类型：%s</p>"
                "<p>备注：%s</p>"
                "<p>multipart：%s</p>"
                "<p>X-OperaMini-Features：<br>%s</p>"
                "<p>已存到服务器：%s</p>"
                "<p>UA：<br>%s</p>"
                "<hr><p>如果「收到字节数」等于手机里文件的字节数、且类型正确，"
                "说明这条上传通道可用。</p>"
                "<p><a href=\"/\">▶ 去聊天首页</a></p>"
                "<p><a href=\"/probe/upload\">再传一次</a> | "
                "<a href=\"/probe\">回探测页</a></p>"
                % (
                    "上传成功 ✅" if saved and not saved.startswith("保存失败") else "上传失败 ❌",
                    h(fn) if fn else "未收到文件",
                    size,
                    h(kind),
                    h(note) if note else "-",
                    "是（说明支持文件上传）" if "multipart/form-data" in ctype else "否",
                    h(feats[:300]),
                    h(saved) if saved else "-",
                    h(ua[:200]),
                )
            )
            return self.send_html(page("上传测试", body))
        if parsed.path.rstrip("/") == "/probe/post":
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(min(length, 4096)).decode("utf-8", "replace")
            return self.send_html(page(
                "探测器：POST",
                "<p><b>POST 已收到</b>（说明浏览器支持 POST 表单）</p>"
                "<p>长度：%d</p><p>原文：</p><p>%s</p>"
                "<p><a href=\"/probe\">回探测页</a></p>" % (length, h(body[:600])),
            ))
        # 兼容 POST 表单提交提问
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw_body = self.rfile.read(min(length, 8192))
        try:
            body = raw_body.decode("utf-8")
        except UnicodeDecodeError:
            body = raw_body.decode("gb18030", "replace")
        form = urllib.parse.parse_qs(body, keep_blank_values=True)
        sid, _ = self.session_id(form)
        return self.redirect(u("/ask", sid, q=(form.get("q", [""])[0])))

    # ---------- 视图 ----------
    def view_upload(self, sid, mode="voice"):
        if mode == "photo":
            title = "图片提问"
            steps = (
                "<p>1. 用手机「相机」拍一张照片；</p>"
                "<p>2. 回到这里点「选择文件」，去 <b>照片</b> 目录选刚拍的那张；</p>"
                "<p>3. 点「上传并发送」，AI 会看图回答。</p>"
            )
        else:
            title = "语音输入"
            steps = (
                "<p>1. 用手机「录音机」录一段话并保存；</p>"
                "<p>2. 回到这里点「选择文件」，去 <b>音频</b> 目录选刚录的 .amr；</p>"
                "<p>3. 点「上传并发送」，AI 会先转成文字再回答。</p>"
            )
        body = (
            "<h1>%s</h1>%s"
            "<form action=\"/upload\" method=\"post\" enctype=\"multipart/form-data\" accept-charset=\"utf-8\">"
            "<input type=\"hidden\" name=\"c\" value=\"%s\">"
            "<p>文件：<input type=\"file\" name=\"f\" size=\"12\"></p>"
            "<p>想问什么（可不填）：</p>"
            "<p><input class=\"inp\" type=\"text\" name=\"q\" size=\"10\" maxlength=\"80\"></p>"
            "<p><input class=\"sub\" type=\"submit\" value=\"上传并发送\"></p>"
            "</form>"
            "<p><a class=\"btn\" href=\"%s\">语音输入</a>"
            "<a class=\"btn\" href=\"%s\">图片提问</a>"
            "<a class=\"btn\" href=\"%s\">回首页</a></p>"
            "<p class=\"small\">录音 → DeepSeek 转文字 → 回答；图片 → DeepSeek 图像理解。</p>"
            % (h(title), steps, h(sid),
               u("/upload", sid, mode="voice"), u("/upload", sid, mode="photo"), u("/", sid))
        )
        return page(title, body)

    def view_home(self, sid):
        with LOCK:
            hist = list(SESSIONS.get(sid, {}).get("history", []))
        included, total, used = select_history(sid, "")
        blocks = []
        for turn in hist[-3:]:
            old_q, old_a = turn["q"], turn["a"]
            q_show = old_q if len(old_q) <= 60 else old_q[:60] + "…"
            a_show = wrap_text(old_a, WRAP_AT * 2).split("\n")[:3]
            blocks.append(
                "<div class=\"card\"><p class=\"me\">我：%s</p><p>%s</p></div>"
                % (h(q_show), "<br>".join(h(x) for x in a_show)))
        recent = "".join(blocks) if blocks else "<p class=\"small\">还没有对话，输入一句话开始。</p>"
        prefill = h(hist[-1]["q"][:60]) if hist else ""

        level = session_think(sid)
        web_on = session_web(sid)
        max_tok = THINK_MAX_TOKENS.get(level, LLM_MAX_TOKENS)

        think_btns = []
        for lv in THINK_LEVELS:
            if lv == level:
                think_btns.append("<b>[%s]</b>" % lv)
            else:
                think_btns.append("<a class=\"btn\" href=\"%s\">%s</a>"
                                  % (u("/set", sid, think=lv), lv))
        think_btns_html = " ".join(think_btns)

        if web_on:
            web_html = ("开　<a class=\"btn\" href=\"%s\">关闭联网</a>"
                        % u("/set", sid, web="0"))
        else:
            web_html = ("关　<a class=\"btn\" href=\"%s\">开启联网</a>"
                        % u("/set", sid, web="1"))

        body = (
            "<h1>AI 聊天</h1>"
            + "<p class=\"small\">诺基亚 3210 · %s · 上下文最多 %d 轮 / %d 字</p>"
              % (h(LLM_MODEL), HISTORY_TURNS, HISTORY_CHARS)
            + "<p><a class=\"btn\" href=\"%s\">语音输入</a>"
              "<a class=\"btn\" href=\"%s\">图片提问</a>"
              "<a class=\"btn\" href=\"%s\">全部对话(%d)</a></p>"
              % (u("/upload", sid, mode="voice"), u("/upload", sid, mode="photo"),
                 u("/history", sid), total)
            + "<p class=\"small\">思考档位：<b>%s</b>（max_tokens %d）<br>切换：%s</p>"
              % (h(THINK_NAMES.get(level, level)), max_tok, think_btns_html)
            + "<p class=\"small\">联网搜索：%s</p>" % web_html
            + "<form action=\"/ask\" method=\"post\" accept-charset=\"utf-8\">"
              "<p><input class=\"inp\" type=\"text\" name=\"q\" size=\"14\" maxlength=\"100\" value=\"%s\"></p>"
              "<input type=\"hidden\" name=\"c\" value=\"%s\">"
              "<p><input class=\"sub\" type=\"submit\" value=\"发送\"></p>"
              "</form>" % (prefill, h(sid))
            + "<p class=\"small\">打不出中文：浏览器设置开“全屏编辑”；也可点快捷问题。</p>"
            + "<p><a class=\"btn\" href=\"%s\">你好</a>"
              "<a class=\"btn\" href=\"%s\">今天几号</a>"
              "<a class=\"btn\" href=\"%s\">讲个冷笑话</a>"
              "<a class=\"btn\" href=\"%s\">清空对话</a></p>"
              % (u("/ask", sid, q="你好，简单介绍一下你自己"),
                 u("/ask", sid, q="今天是几月几号？星期几？"),
                 u("/ask", sid, q="讲一个冷笑话"),
                 u("/new", sid))
            + "<p class=\"small\">上下文：将带最近 %d 轮 / 约 %d 字（会话共 %d 轮；预算 %d 轮 / %d 字）。</p>"
              % (len(included), used, total, HISTORY_TURNS, HISTORY_CHARS)
            + "<p class=\"small\"><a href=\"%s\">查看上下文详情</a> · <a href=\"%s\">全部对话</a></p>"
              % (u("/context", sid), u("/history", sid))
            + "<hr><h2>最近对话</h2>" + recent
        )
        return page("AI 聊天", body)

    def view_ask(self, sid, qs):
        q = (qs.get("q", [""])[0] or "").strip()
        if not q:
            return page("提示", "<p>问题是空的。</p><p><a href=\"%s\">回首页</a></p>" % u("/", sid))
        if len(q) > 400:
            q = q[:400]
        jid = secrets.token_urlsafe(6)
        think = session_think(sid)
        web = session_web(sid)
        with LOCK:
            JOBS[jid] = {"q": q, "sid": sid, "status": "running",
                         "answer": "", "error": "", "created": now(),
                         "think": think, "web": web}
            SESSIONS.setdefault(sid, {"history": [], "created": now()})
        threading.Thread(target=run_job, args=(jid,), daemon=True).start()
        # 同步等待：这段时间内答完就直接跳到结果页，不用中间刷新页。
        # 思考档位越高越慢，按档位用不同等待预算。
        wait = THINK_ASK_WAIT.get(think, ASK_WAIT) if think != "off" else ASK_WAIT
        deadline = time.time() + max(0.0, wait)
        while time.time() < deadline:
            with LOCK:
                st = JOBS[jid]["status"]
            if st != "running":
                break
            time.sleep(0.2)
        with LOCK:
            st = JOBS[jid]["status"]
        if st == "done":
            return self.redirect(u("/r", sid, id=jid))
        if st == "error":
            return self.send_html(page(
                "出错了",
                "<p><b>AI 出错了</b></p><p>%s</p>"
                "<p><a href=\"%s\">重问一次</a> | <a href=\"%s\">回首页</a></p>"
                % (h((JOBS[jid].get("error") or "")[:400]), u("/ask", sid, q=q), u("/", sid)),
            ))
        return page(
            "思考中",
            "<p><b>我：</b>%s</p><hr><p>AI 正在思考…</p>"
            "<p><a href=\"%s\">▶ 查看回答</a></p>"
            "<p>（点上面的链接查看结果；Opera Mini 不会自动刷新）</p>"
            % (h(q), h(u("/w", sid, id=jid))),
            head_extra="<meta http-equiv=\"refresh\" content=\"5;url=%s\">" % u("/w", sid, id=jid),
        )

    def view_wait(self, sid, qs):
        jid = (qs.get("id", [""])[0] or "").strip()
        with LOCK:
            job = JOBS.get(jid)
        if not job:
            return self.send_html(page("过期", "<p>这次提问已过期。</p><p><a href=\"%s\">回首页</a></p>"
                                       % u("/", sid)))
        elapsed = now() - job["created"]
        if job["status"] == "done":
            return self.redirect(u("/r", sid, id=jid))
        if job["status"] == "error" or elapsed > JOB_TIMEOUT:
            msg = job.get("error") or "等待超时，请重试。"
            return self.send_html(page(
                "出错了",
                "<p><b>AI 出错了</b></p><p>%s</p>"
                "<p><a href=\"%s\">重问一次</a> | <a href=\"%s\">回首页</a></p>"
                % (h(msg[:400]), u("/ask", sid, q=job["q"]), u("/", sid)),
            ))
        delay = 5 if elapsed < 20 else 10
        return self.send_html(page(
            "思考中",
            "<p><b>我：</b>%s</p><hr><p>已等 %d 秒，AI 还在写…</p>"
            "<p><a href=\"%s\">▶ 查看回答</a></p>"
            "<p>（按左软键“重载”也行）</p>"
            % (h(job["q"]), int(elapsed), h(u("/w", sid, id=jid))),
            head_extra="<meta http-equiv=\"refresh\" content=\"%d;url=%s\">"
                       % (delay, u("/w", sid, id=jid)),
        ))

    def view_answer(self, sid, qs):
        jid = (qs.get("id", [""])[0] or "").strip()
        try:
            p = max(0, int((qs.get("p", ["0"])[0] or "0")))
        except ValueError:
            p = 0
        with LOCK:
            job = JOBS.get(jid)
        if not job or job["status"] != "done":
            return page("过期", "<p>这条回答找不到了。</p><p><a href=\"%s\">回首页</a></p>" % u("/", sid))
        answer = job["answer"]
        chunks = split_pages(answer)
        p = min(p, len(chunks) - 1)
        nav = []
        if p > 0:
            nav.append("<a class=\"btn\" href=\"%s\">上一页</a>" % u("/r", sid, id=jid, p=p - 1))
        if p < len(chunks) - 1:
            nav.append("<a class=\"btn\" href=\"%s\">下一页</a>" % u("/r", sid, id=jid, p=p + 1))
        follow = (
            "<p><a class=\"btn\" href=\"%s\">再详细点</a>"
            "<a class=\"btn\" href=\"%s\">更简短</a>"
            "<a class=\"btn\" href=\"%s\">换个说法</a></p>"
            % (
                u("/ask", sid, q="把上一个问题回答得更详细一些，分点说明。"),
                u("/ask", sid, q="把上一个回答压缩到 60 字以内，只保留结论。"),
                u("/ask", sid, q="用更通俗的话重新回答上一个问题。"),
            )
        )
        transcript_html = ""
        if job.get("transcript"):
            transcript_html = "<p class=\"me\"><b>语音识别：</b>%s</p>" % render_answer(job["transcript"])
        included, total, used = select_history(sid, "")
        lvl = normalize_think(job.get("think"))
        tags = []
        if lvl != "off":
            tags.append("深度思考 " + lvl)
        if job.get("web"):
            tags.append("联网")
        think_tag = (" · " + " · ".join(tags)) if tags else ""
        body = (
            "<p class=\"me\">我：%s</p>"
            "%s"
            "<div class=\"ai\">%s</div>"
            "<p class=\"small\">第 %d/%d 页 · 用时 %s 秒 · 上下文 %d 轮/%d 字%s</p>"
            "<p>%s</p>"
            "<form action=\"/ask\" method=\"post\" accept-charset=\"utf-8\">"
            "<p><input class=\"inp\" type=\"text\" name=\"q\" size=\"14\" maxlength=\"100\" value=\"\"></p>"
            "<input type=\"hidden\" name=\"c\" value=\"%s\">"
            "<p><input class=\"sub\" type=\"submit\" value=\"发送下一句\"></p>"
            "</form>"
            "%s"
            "<p><a class=\"btn\" href=\"%s\">语音输入</a>"
            "<a class=\"btn\" href=\"%s\">图片提问</a>"
            "<a class=\"btn\" href=\"%s\">全部对话</a>"
            "<a class=\"btn\" href=\"%s\">回首页</a></p>"
            % (
                h(job["q"]),
                transcript_html,
                render_answer(chunks[p]),
                p + 1, len(chunks), job.get("elapsed", "?"), len(included), used, think_tag,
                " ".join(nav),
                h(sid),
                follow,
                u("/upload", sid, mode="voice"), u("/upload", sid, mode="photo"),
                u("/history", sid), u("/", sid),
            )
        )
        return page("回答", body)

    def view_history(self, sid):
        """一次性看本次会话的全部历史（含被裁掉、不再发给模型的旧轮次）。"""
        with LOCK:
            hist = list(SESSIONS.get(sid, {}).get("history", []))
        included, total, used = select_history(sid, "")
        start = total - len(included)
        parts = [
            "<h1>全部对话</h1>",
            "<p class=\"small\">共 %d 轮。最近 %d 轮（约 %d 字）会作为上下文发给模型，"
            "更早的只存档、不再发送。</p>" % (total, len(included), used),
        ]
        if not hist:
            parts.append("<p>还没有对话。</p>")
        for i, turn in enumerate(hist):
            q, a = turn["q"], turn["a"]
            tag = "将带入上下文" if i >= start else "仅存档"
            extra = []
            lv = normalize_think(turn.get("think"))
            if lv != "off":
                extra.append("思考 " + lv)
            if turn.get("web"):
                extra.append("联网")
            if extra:
                tag += " · " + " · ".join(extra)
            parts.append(
                "<div class=\"card\"><p class=\"small\">第 %d 轮 · %s</p>"
                "<p class=\"me\">我：%s</p><p>%s</p></div>"
                % (i + 1, tag, h(q).replace("\n", "<br>"), render_answer(a)))
        parts.append(
            "<p><a class=\"btn\" href=\"%s\">上下文详情</a>"
            "<a class=\"btn\" href=\"%s\">回首页</a></p>"
            % (u("/context", sid), u("/", sid)))
        return page("全部对话", "".join(parts))

    def view_context(self, sid):
        """看清楚：下一次提问会发给 DeepSeek 的完整内容与上下文预算。"""
        included, total, used = select_history(sid, "")
        level = session_think(sid)
        web_on = session_web(sid)
        thinking = THINK_NAMES.get(level, level)
        max_tok = THINK_MAX_TOKENS.get(level, LLM_MAX_TOKENS)
        parts = [
            "<h1>上下文详情</h1>",
            "<p class=\"small\">模型 %s · 思考档位：%s（reasoning_effort=%s）· max_tokens %d · 联网：%s</p>"
            % (h(LLM_MODEL), thinking, level if level != "off" else "-", max_tok,
               "开" if web_on else "关"),
            "<p class=\"small\">联网工具：%s</p>"
            % ("已声明 deepseek_web_search + deepseek_read_url（历史 assistant 消息原样回传）"
               if web_on else "未声明"),
            "<p class=\"small\">DeepSeek deepseek-flash 官方上下文上限 1M tokens；"
            "本服务每次请求只带：系统提示 + 最近 %d 轮历史（约 %d 字）+ 本轮问题。</p>"
            % (HISTORY_TURNS, HISTORY_CHARS),
            "<p><b>系统提示词</b>（%d 字）：</p><div class=\"card\">%s</div>"
            % (len(SYSTEM_PROMPT), h(SYSTEM_PROMPT)),
            "<p>历史：共 %d 轮；<b>将带入 %d 轮</b>（约 %d 字）；未带入的旧对话 %d 轮。</p>"
            % (total, len(included), used, total - len(included)),
        ]
        for i, turn in enumerate(included):
            parts.append(
                "<div class=\"card\"><p class=\"small\">历史 %d · user</p><p>%s</p>"
                "<p class=\"small\">历史 %d · assistant</p><p>%s</p></div>"
                % (i + 1, h(turn["q"]).replace("\n", "<br>"), i + 1,
                   render_answer(turn["a"])))
        parts.append(
            "<p class=\"small\">下一条问题会作为最后一条 user 消息追加在末尾。</p>"
            "<p><a class=\"btn\" href=\"%s\">全部对话</a>"
            "<a class=\"btn\" href=\"%s\">回首页</a></p>"
            % (u("/history", sid), u("/", sid)))
        return page("上下文详情", "".join(parts))

    # ---------- 能力探测器 ----------
    def handle_probe(self, path, qs):
        ua = self.headers.get("User-Agent", "-")
        proto = self.request_version
        if path == "/probe/land":
            js = (qs.get("js", ["?"])[0])
            hdrs = "".join("<br>%s: %s" % (h(k), h(v)) for k, v in self.headers.items())
            body = (
                "<p><b>探测结果</b></p>"
                "<p>JavaScript：%s</p>"
                "<p>HTTP 版本：%s</p>"
                "<p>UA：<br>%s</p>"
                "<p>请求头：</p><p>%s</p><hr>"
                "<p>其他测试：</p>"
                "<p><a href=\"/probe/cookie\">cookie 往返测试</a></p>"
                "<p><a href=\"/probe/form\">POST 表单测试</a></p>"
                "<p><a href=\"/probe/upload\">文件上传测试（语音/图片的关键）</a></p>"
                "<p><a href=\"/probe\">重新探测</a></p>"
                "<p><a href=\"/\">▶ 去聊天首页</a></p>"
                % ("支持（JS 跳转生效）" if js == "1" else "不支持（走到了 meta refresh 兜底）",
                   h(proto), h(ua), hdrs)
            )
            return self.send_html(page("探测结果", body))
        if path == "/probe/cookie":
            return self.redirect("/probe/cookie2", cookie=["probe_ok=1; Path=/; Max-Age=3600"])
        if path == "/probe/cookie2":
            ok = self.cookies().get("probe_ok") == "1"
            return self.send_html(page(
                "探测器：cookie",
                "<p>cookie：%s</p><p>UA：%s</p><p><a href=\"/probe\">回探测页</a></p>"
                % ("支持（回传成功）" if ok else "不支持或未回传", h(ua)),
            ))
        if path == "/probe/form":
            return self.send_html(page(
                "探测器：POST 表单",
                "<form action=\"/probe/post\" method=\"post\">"
                "<p>随便写点字：<input type=\"text\" name=\"t\" size=\"10\"></p>"
                "<p><input type=\"submit\" value=\"POST 提交\"></p></form>"
                "<p><a href=\"/probe\">回探测页</a></p>",
            ))
        if path == "/probe/upload":
            return self.send_html(page(
                "探测器：文件上传",
                "<p><b>文件上传测试</b></p>"
                "<p>如果能弹出文件选择框，选一个录音(.amr)或照片(.jpg)，"
                "再点“上传”，就能确认手机浏览器能不能直接上传文件。</p>"
                "<form action=\"/probe/upload\" method=\"post\" "
                "enctype=\"multipart/form-data\" accept-charset=\"utf-8\">"
                "<p>文件：<input type=\"file\" name=\"f\" size=\"12\"></p>"
                "<p>备注：<input type=\"text\" name=\"note\" size=\"8\"></p>"
                "<p><input type=\"submit\" value=\"上传\"></p></form>"
                "<p><a href=\"/\">▶ 去聊天首页</a></p>"
                "<p><a href=\"/probe\">回探测页</a></p>",
            ))
        # 主探测页：先让 JS 抢跳，JS 不可用则 8 秒后 meta refresh 兜底
        body = (
            "<p><b>浏览器能力探测</b></p>"
            "<p>页面会在几秒内自动跳转到结果页；如果一直停在这里，说明 refresh 跳转也不可用。</p>"
            "<p>UA：<br>%s</p>"
            "<p><a href=\"/\">▶ 去聊天首页</a></p>" % h(ua)
        )
        head = (
            "<script type=\"text/javascript\">location.replace('/probe/land?js=1');</script>"
            "<meta http-equiv=\"refresh\" content=\"8;url=/probe/land?js=0\">"
        )
        return self.send_html(page("能力探测", body, head_extra=head))

    def log_message(self, fmt, *args):  # 静音默认日志，用我们自己的
        pass


def main():
    if not LLM_MOCK and not LLM_KEY:
        print("提示：未设置 LLM_KEY，已自动切到 mock 模式（加 LLM_MOCK=1 可显式开启）。",
              flush=True)
        globals()["LLM_MOCK"] = True
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print("NokiaChat 已启动： http://%s:%d/   （模拟模式=%s）" % (HOST, PORT, LLM_MOCK), flush=True)
    print("手机能力探测： http://<你的公网地址>/probe", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。", flush=True)


if __name__ == "__main__":
    main()
