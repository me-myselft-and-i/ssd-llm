"""Exercise the native CLI, configuration, HTTP API, and graceful shutdown.

Uses only the Python standard library. Supply --model for offline testing;
otherwise downloads a checksum-verified 1.2 MB TinyStories test model.
This checks execution and transport, not model quality or large-model speed.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


MODEL_URL = "https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf"
MODEL_SHA256 = "270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d"


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def smoke_test(binary, source_model):
    with tempfile.TemporaryDirectory(prefix="ssd-llm Windows 测试 ") as temporary:
        work = Path(temporary)
        model = work / "test model.gguf"
        if source_model:
            shutil.copyfile(source_model, model)
        else:
            with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
                data = response.read()
            check(hashlib.sha256(data).hexdigest() == MODEL_SHA256, "Test model checksum mismatch")
            model.write_bytes(data)

        env = os.environ.copy()
        env.pop("SSD_LLM_CONFIG", None)
        env["APPDATA"] = str(work / "AppData")
        env["USERPROFILE"] = str(work / "User Profile")
        env["XDG_CONFIG_HOME"] = str(work / "AppData")
        env["RUST_LOG"] = "info"

        def cli(*arguments, environment=None):
            result = subprocess.run(
                [str(binary), *map(str, arguments)], cwd=work,
                env=environment or env, capture_output=True,
                encoding="utf-8", errors="replace", timeout=60,
            )
            check(result.returncode == 0, f"CLI failed: {arguments}\n{result.stdout}\n{result.stderr}")
            return result.stdout

        config = work / "AppData" / "ssd-llm" / "ssd-llm.toml"
        config.parent.mkdir(parents=True)
        config.write_text('[model]\nmemory_budget = "64M"\n', encoding="utf-8")
        check("Memory budget: 64M" in cli("config"), "User configuration not loaded")
        local_config = work / "ssd-llm.toml"
        local_config.write_text('[model]\nmemory_budget = "32M"\n', encoding="utf-8")
        check("Memory budget: 32M" in cli("config"), "Local configuration must take precedence")
        override_env = dict(env, SSD_LLM_CONFIG=str(config))
        check("Memory budget: 64M" in cli("config", environment=override_env), "Explicit configuration must take precedence")
        local_config.unlink()
        if os.name == "nt":
            fallback = work / "User Profile" / "AppData" / "Roaming" / "ssd-llm" / "ssd-llm.toml"
            fallback.parent.mkdir(parents=True)
            fallback.write_text('[model]\nmemory_budget = "16M"\n', encoding="utf-8")
            fallback_env = dict(env)
            fallback_env.pop("APPDATA")
            check("Memory budget: 16M" in cli("config", environment=fallback_env), "USERPROFILE fallback not loaded")
        print("PASS: configuration discovery and precedence (spaces and Unicode)", flush=True)

        cli("--help")
        cli("info", model)
        generated = cli("run", model, "--memory-budget", "1M", "--prompt", "Once upon a time", "--max-tokens", "8", "--temperature", "0")
        check(re.search(r"Generated: [1-9]\d*", generated), f"No CLI tokens generated:\n{generated}")
        print("PASS: native model loading and CPU generation", flush=True)

        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        # Bypass proxy environment variables for local requests.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        def request(path, body=None):
            payload = None if body is None else json.dumps(body).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=payload,
                                         headers={"Content-Type": "application/json"})
            with opener.open(req, timeout=30) as response:
                return json.load(response)

        log_path = work / "server.log"
        with log_path.open("w", encoding="utf-8") as log:
            server = subprocess.Popen(
                [str(binary), "serve", str(model), "--host", "127.0.0.1", "--port", str(port),
                 "--memory-budget", "1M", "--adaptive-memory", "--prompt-cache"],
                cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
            )
            try:
                deadline = time.monotonic() + 30
                while True:
                    check(server.poll() is None, "Server exited before becoming healthy")
                    try:
                        health = request("/health")
                        break
                    except (urllib.error.URLError, TimeoutError):
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Server did not become healthy")
                        time.sleep(0.1)
                check(health["status"] == "healthy", f"Unexpected health: {health}")
                check(request("/v1/models")["data"], "Model listing is empty")
                response = request("/api/generate", {"prompt": "Once upon a time", "num_predict": 4, "temperature": 0, "stream": False})
                check(response["done"] and response["eval_count"] > 0, f"No API tokens: {response}")
                chat = request("/v1/chat/completions", {"messages": [{"role": "user", "content": "Once upon a time"}], "max_tokens": 4, "temperature": 0, "stream": False})
                check(chat["choices"], f"No OpenAI completion: {chat}")
                print("PASS: health, model listing, Ollama generation, OpenAI chat", flush=True)

                if os.name == "nt":
                    server.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    server.send_signal(signal.SIGTERM)
                check(server.wait(timeout=15) == 0, "Server did not exit cleanly")
                check((work / ".ssd-llm-cache" / "prompt_cache.bin").exists(), "Prompt cache not saved on shutdown")
            finally:
                if server.poll() is None:
                    server.kill()
                    server.wait(timeout=10)
                log.flush()
                logs = log_path.read_text(encoding="utf-8", errors="replace")
                if sys.exc_info()[0] is not None:
                    print(logs, file=sys.stderr)
        check("Server stopped gracefully" in logs, "Graceful shutdown was not observed")
        print("PASS: native console shutdown and prompt-cache persistence", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--model", type=Path, help="Use an existing GGUF model instead of downloading the test model")
    parser.add_argument("--console-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if os.name == "nt" and not args.console_worker:
        # CI/desktop processes may have no console. Use an isolated, hidden
        # console so CTRL_BREAK reaches only our server process group.
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = subprocess.SW_HIDE
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--console-worker"],
            creationflags=subprocess.CREATE_NEW_CONSOLE, startupinfo=startup,
            capture_output=True, encoding="utf-8", errors="replace", timeout=180,
            env=dict(os.environ, PYTHONIOENCODING="utf-8"),
        )
        print(result.stdout, end="")
        print(result.stderr, end="", file=sys.stderr)
        return result.returncode
    smoke_test(args.binary.resolve(), args.model.resolve() if args.model else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
