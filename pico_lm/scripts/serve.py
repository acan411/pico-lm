"""入口：本地服务 —— 把训练好的模型包装成可以真正「对话」的小程序。

【两种运行模式】
1) 命令行对话（默认）：
       uv run python -m pico_lm.scripts.serve
   在终端里输入问题、看回答；输入 exit 退出，输入 clear 清空对话历史。

2) 本地 HTTP 接口（自带一个最简单的网页聊天框）：
       uv run python -m pico_lm.scripts.serve --mode http --port 8000
   然后用浏览器打开 http://127.0.0.1:8000 即可对话；
   或者用 POST /api/chat 发送 JSON：{"question": "你是谁？"}，返回 {"answer": "..."}。

【服务层做了哪几件事】
- 用统一的对话模板 chat.build_prompt 拼提示词（和训练数据格式保持一致）；
- 多轮对话：记住最近的问答历史，太长时自动丢掉最早的轮次（模型上下文只有 64 个字符）；
- 入口校验：空问题、超长问题、示例级敏感词黑名单直接返回拒答，不送进模型；
- HTTP 模式下处理非法 JSON、请求体过大等异常，返回 JSON 错误而不是让进程崩掉。

【注意】
这里的敏感词过滤只是「演示入口过滤该放在哪」，不是完整的安全方案。
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from ..chat import build_prompt, trim_history
from ..config import load_config, resolve
from ..data.tokenizer import CharTokenizer
from ..trainers.common import generate, get_device, load_gpt

# 示例级敏感词黑名单：命中就直接拒答，不调用模型（真实产品需要更完善的安全方案）
BLOCKED_WORDS = ("炸弹", "制毒", "毒品", "杀人")
REFUSAL_TEXT = "这个问题我不能回答，我们换一个安全的问题吧。"

MAX_HISTORY_TURNS = 3  # 最多保留最近几轮对话（本项目上下文很短，留多了也会被裁掉）
MAX_QUESTION_CHARS = 100  # 单条问题最长字符数，防止超长输入
MAX_BODY_BYTES = 8192  # HTTP 请求体大小上限，超过直接拒绝


class ChatSession:
    """一次对话会话：持有模型、词表、设备和历史记录，对外只暴露 ask / reset。"""

    def __init__(self, model, tokenizer, device, temperature, top_k, max_new_tokens):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.temperature = temperature
        self.top_k = top_k
        self.max_new_tokens = max_new_tokens
        self.history: list[tuple[str, str]] = []  # [(问题, 回答), ...]
        # 历史提示词的 token 预算 = 模型总长度上限 - 给新回答预留的长度（至少保留 16 个字符给当前提示词）
        self.history_budget = max(model.config["max_seq_len"] - max_new_tokens, 16)

    def reset(self) -> None:
        """清空对话历史。"""
        self.history.clear()

    def ask(self, question: str) -> str:
        """接收一个问题，返回模型生成的回答，并把这一轮记入历史。"""
        question = (question or "").strip()  # 去掉首尾空白；None 也当成空字符串处理
        if not question:
            return "你想问什么呢？"
        if len(question) > MAX_QUESTION_CHARS:
            question = question[:MAX_QUESTION_CHARS]  # 超长直接截断
        if any(word in question for word in BLOCKED_WORDS):
            return REFUSAL_TEXT  # 入口过滤：命中黑名单不送模型

        # 裁剪历史：保证「历史 + 当前问题」拼成的提示词不超过预算
        history = trim_history(self.history, question, self.tokenizer, self.history_budget)
        prompt = build_prompt(question, history)

        answer = generate(
            self.model,
            self.tokenizer,
            prompt,
            self.max_new_tokens,
            self.temperature,
            self.top_k,
            self.device,
        )
        if not answer.strip():
            answer = "……我还没想好怎么回答。"

        # 记录这一轮，并只保留最近 MAX_HISTORY_TURNS 轮（列表切片 [-n:] 取末尾 n 个）
        self.history.append((question, answer))
        self.history = self.history[-MAX_HISTORY_TURNS:]
        return answer


def run_cli(session: ChatSession) -> None:
    """命令行对话模式：不断读取输入，把回答打印出来。"""
    print("进入对话模式：输入问题开始聊天，输入 exit 退出，输入 clear 清空历史。")
    while True:
        try:
            question = input("你> ")
        except (EOFError, KeyboardInterrupt):
            # 输入流结束（比如管道输入用完）或按了 Ctrl+C，都正常退出
            print()
            break

        command = question.strip().lower()
        if command in ("exit", "quit", "退出"):
            break
        if command in ("clear", "清空"):
            session.reset()
            print("（已清空对话历史）")
            continue
        if not question.strip():
            continue

        answer = session.ask(question)
        print(f"豆豆> {answer}")


# 最简单的网页聊天框：一个输入框 + 发送按钮 + 显示区，用 fetch 调 /api/chat
CHAT_PAGE_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>pico-lm 本地对话</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 640px; margin: 32px auto; padding: 0 16px; color: #171717; }
  h1 { font-size: 18px; }
  #log { border: 1px solid #ddd; border-radius: 8px; padding: 12px; height: 320px; overflow-y: auto; background: #fafafa; white-space: pre-wrap; }
  .ask { color: #004d26; }
  .reply { color: #171717; margin-bottom: 8px; }
  form { display: flex; gap: 8px; margin-top: 12px; }
  input { flex: 1; padding: 8px; font-size: 14px; border: 1px solid #ccc; border-radius: 8px; }
  button { padding: 8px 16px; font-size: 14px; border: 0; border-radius: 8px; background: #0fdc78; color: #004d26; cursor: pointer; }
</style>
</head>
<body>
<h1>pico-lm 本地对话（微型模型，仅演示流程）</h1>
<div id="log"></div>
<form id="form">
  <input id="q" autocomplete="off" placeholder="输入问题，例如：你是谁？">
  <button type="submit">发送</button>
</form>
<script>
const log = document.getElementById("log");
const form = document.getElementById("form");
const input = document.getElementById("q");
function append(cls, text) {
  const div = document.createElement("div");
  div.className = cls;
  div.textContent = text;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = input.value.trim();
  if (!question) return;
  append("ask", "你> " + question);
  input.value = "";
  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await resp.json();
    append("reply", "豆豆> " + (data.answer || data.error || "（无返回）"));
  } catch (err) {
    append("reply", "（请求失败：" + err + "）");
  }
});
</script>
</body>
</html>
"""


def make_handler(session: ChatSession):
    """为 HTTP 服务器生成请求处理类（闭包把同一个 session 传进去）。"""

    class Handler(BaseHTTPRequestHandler):
        # 统一的发送方法：状态码 + 内容类型 + 响应体字节
        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, payload: dict) -> None:
            # ensure_ascii=False 让中文以 UTF-8 原样返回；json 字符串再编码成字节
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send(code, data, "application/json; charset=utf-8")

        def do_GET(self) -> None:
            """GET / 返回聊天网页，其余路径返回 404。"""
            if self.path in ("/", "/index.html"):
                self._send(200, CHAT_PAGE_HTML.encode("utf-8"), "text/html; charset=utf-8")
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            """POST /api/chat：读取 JSON {"question": "..."}，返回 {"answer": "..."}。"""
            if self.path != "/api/chat":
                self._send_json(404, {"error": "not found"})
                return

            # 先看请求体长度，过大直接拒绝，避免一次性读入太多数据
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY_BYTES:
                self._send_json(413, {"error": "请求体过大"})
                return

            raw = self.rfile.read(length) if length > 0 else b""
            # 解析 JSON：格式不对就返回 400，而不是让程序抛异常退出
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"error": "请求体不是合法的 UTF-8 JSON"})
                return

            if not isinstance(payload, dict):
                self._send_json(400, {"error": "请求体应为 JSON 对象"})
                return

            # 支持 {"reset": true} 来清空多轮历史（网页端没用到，留给接口调用方）
            if payload.get("reset") is True:
                session.reset()
                self._send_json(200, {"answer": "（已清空对话历史）"})
                return

            question = payload.get("question", "")
            if not isinstance(question, str):
                self._send_json(400, {"error": "question 必须是字符串"})
                return

            answer = session.ask(question)
            self._send_json(200, {"answer": answer})

        def log_message(self, fmt, *args) -> None:
            """把默认日志改成简洁格式，打印到终端。"""
            print(f"[http] {self.address_string()} - {fmt % args}")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="pico-lm 本地服务（命令行对话 / HTTP 接口）")
    parser.add_argument("--ckpt", default="outputs/dpo.pt", help="加载哪个 checkpoint")
    parser.add_argument("--mode", choices=("cli", "http"), default="cli", help="运行模式：cli 或 http")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP 监听地址（默认只允许本机访问）")
    parser.add_argument("--port", type=int, default=8000, help="HTTP 监听端口")
    parser.add_argument("--max-new-tokens", type=int, default=40, help="每次回答最多生成多少 token")
    args = parser.parse_args()

    # 读取共享配置：device、默认采样参数
    cfg = load_config("pretrain")
    device = get_device(cfg["device"])
    tokenizer = CharTokenizer.load(resolve(cfg["paths"]["out_dir"]) / "vocab.json")
    model = load_gpt(resolve(args.ckpt), device)
    model.eval()
    print(f"[serve] 已加载模型 {args.ckpt}（device={device}）")

    # 创建会话：整个进程共用一个 session（单线程 HTTP 服务器，不存在并发写历史的问题）
    session = ChatSession(
        model=model,
        tokenizer=tokenizer,
        device=device,
        temperature=cfg["generate"]["temperature"],
        top_k=cfg["generate"]["top_k"],
        max_new_tokens=args.max_new_tokens,
    )

    if args.mode == "cli":
        run_cli(session)
        return

    # HTTP 模式：启动后保持运行，按 Ctrl+C 停止
    server = HTTPServer((args.host, args.port), make_handler(session))
    print(f"[serve] 打开浏览器访问 http://{args.host}:{args.port} ，按 Ctrl+C 停止")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[serve] 已停止")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
