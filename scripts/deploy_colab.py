#!/usr/bin/env python3
"""使用 google-colab-cli 一键部署 colab-llm 中的加固版 Notebook。

特点：
- 直接读取仓库中对应的加固版 .ipynb，避免脚本与 Notebook 逻辑分叉
- 默认以非交互方式跳过 drive.mount（若用户已手工执行 `colab drivemount -s <name>` 则自动复用 Drive 缓存）
- 自动提取第 5 步输出的 COLAB_LLM_URL / COLAB_LLM_KEY / COLAB_LLM_MODEL，写入权限为 600 的 .env
- 支持 --from-step 从任意步骤续跑，支持 --reuse 复用已有会话

用法示例：
  python3 scripts/deploy_colab.py --model glm --session glm --gpu G4
  python3 scripts/deploy_colab.py --model flash-next --session flash --gpu G4
  python3 scripts/deploy_colab.py --model qwen27b --session qwen --gpu H100
  python3 scripts/deploy_colab.py --model glm --session glm --reuse --from-step 3
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent

MODELS = {
    "glm": {
        "notebook": "notebooks/04_serve_glm_strata.ipynb",
        "default_gpu": "G4",
        "deploy_cells": [1, 2, 3, 4, 5],
        "test_cell": 6,
    },
    "flash-next": {
        "notebook": "notebooks/03_serve_flash_next.ipynb",
        "default_gpu": "G4",
        "deploy_cells": [1, 2, 3, 4, 5],
        "test_cell": 6,
    },
    "qwen4-35b": {
        "notebook": "notebooks/05_serve_qwen4_35b.ipynb",
        "default_gpu": "L4",
        "deploy_cells": [1, 2, 3, 4, 5],
        "test_cell": 6,
    },
    "qwen4-cyber": {
        "notebook": "notebooks/05_serve_qwen4_35b.ipynb",
        "default_gpu": "L4",
        "deploy_cells": [1, 2, 3, 4, 5],
        "test_cell": 6,
    },
    "qwen27b": {
        "notebook": "notebooks/02_serve.ipynb",
        "default_gpu": "A100",
        "deploy_cells": [1, 2, 3, 5],
        "test_cell": 4,
    },
}


def load_cell(nb_path: Path, cell_idx: int, skip_drive_mount: bool = True) -> str:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    src = "".join(nb["cells"][cell_idx]["source"])
    if skip_drive_mount:
        # 避免非交互 CLI 模式下 drive.mount() 卡住等待终端输入；若用户事先执行过 `colab drivemount`，
        # /content/drive/MyDrive 已存在，仍会自动复用 Drive 中的编译缓存和 secrets.json。
        src = src.replace(
            "        from google.colab import drive\n        drive.mount('/content/drive')",
            "        print('ℹ️ CLI 模式跳过交互式 drive.mount（如需 Drive 缓存，可先运行 colab drivemount）')",
        ).replace(
            "from google.colab import drive\ndrive.mount('/content/drive')",
            "import os\nif not os.path.isdir('/content/drive/MyDrive'):\n"
            "    print('ℹ️ CLI 模式跳过交互式 drive.mount（如需 Drive 缓存，可先运行 colab drivemount）')",
        )
    return src


def _colab_env() -> dict[str, str]:
    """Ensure SSL_CERT_FILE is set on macOS Python installs so websocket-client trusts system/certifi CAs."""
    env = os.environ.copy()
    if not env.get("SSL_CERT_FILE"):
        candidates = []
        try:
            import certifi  # type: ignore
            candidates.append(Path(certifi.where()))
        except Exception:
            pass
        candidates.extend(Path.home().glob(".local/share/uv/tools/google-colab-cli/lib/python*/site-packages/certifi/cacert.pem"))
        candidates.append(Path("/etc/ssl/cert.pem"))
        for c in candidates:
            if c.is_file():
                env["SSL_CERT_FILE"] = str(c)
                break
    return env


def run_cmd(cmd: list[str], capture: bool = False, retries: int = 3) -> subprocess.CompletedProcess[str]:
    env = _colab_env()
    for attempt in range(1, retries + 1):
        print(f"\n>>> {' '.join(cmd)}" + (f" (retry {attempt}/{retries})" if attempt > 1 else ""), flush=True)
        if not capture:
            res = subprocess.run(cmd, text=True, env=env)
            if res.returncode == 0:
                return res
            if attempt == retries:
                sys.exit(res.returncode)
            continue

        # 同时流式打印到终端并捕获 stdout；检测 colab-cli 偶发 WebSocket 断连卡死并自动清理重试
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        lines: list[str] = []
        ws_lost = False
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lines.append(line)
            if "RuntimeError: Connection was lost." in line or "WebSocketConnectionClosedException" in line:
                ws_lost = True
                proc.kill()
                break
        rc = proc.wait()
        out = "".join(lines)
        if rc == 0 and not ws_lost:
            return subprocess.CompletedProcess(cmd, rc, stdout=out, stderr="")
        if ws_lost and attempt < retries:
            print("⚠️ colab-cli WebSocket 偶发断连，3 秒后自动重试...", flush=True)
            import time
            time.sleep(3)
            continue
        sys.exit(rc or 1)
    sys.exit(1)


def write_env_atomic(env_path: Path, values: dict[str, str]) -> None:
    existing: dict[str, str] = {}
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                existing[k.strip()] = v.strip()
    existing.update(values)
    tmp = env_path.with_suffix(".env.tmp")
    content = "\n".join(f"{k}={v}" for k, v in existing.items()) + "\n"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, content.encode("utf-8"))
    finally:
        os.close(fd)
    os.replace(tmp, env_path)
    print(f"\n✅ 已更新 {env_path}（权限 600）")


def parse_env_output(output: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for key in ("COLAB_LLM_URL", "COLAB_LLM_KEY", "COLAB_LLM_MODEL"):
        m = re.search(rf"^{key}=(.+)$", output, re.MULTILINE)
        if m:
            found[key] = m.group(1).strip()
    return found


def sync_magpie(provider_id: str, values: dict[str, str]) -> None:
    magpie = Path("/Applications/magpie.app/Contents/MacOS/magpie")
    if not magpie.is_file():
        print("⚠️ 未找到 Magpie (/Applications/magpie.app)，跳过同步")
        return
    url = values.get("COLAB_LLM_URL", "").rstrip("/")
    key = values.get("COLAB_LLM_KEY", "")
    model = values.get("COLAB_LLM_MODEL", "glm-5.3-flash")
    if not (url and key):
        print("⚠️ 缺少 COLAB_LLM_URL / COLAB_LLM_KEY，跳过 Magpie 同步")
        return
    anth = url.removesuffix("/v1")
    exists = subprocess.run([str(magpie), "provider", provider_id], capture_output=True, text=True).returncode == 0
    if exists:
        cmd = [str(magpie), "provider", "set", provider_id,
               f"url={url}", f"anthropic={anth}", f"key={key}", f"models={model}",
               "context=512k", "user-agent=magpie"]
    else:
        cmd = [str(magpie), "provider", "add", f"Colab {model}", f"id={provider_id}",
               f"url={url}", f"anthropic={anth}", f"key={key}", f"models={model}",
               "context=512k", "user-agent=magpie"]
    res = subprocess.run(cmd, text=True)
    if res.returncode == 0:
        print(f"✅ 已同步 Magpie provider `{provider_id}` ({model})")
        subprocess.run([str(magpie), "provider", "test", provider_id], text=True)
    else:
        print(f"⚠️ Magpie 同步失败（退出码 {res.returncode}）")


def run_keepalive_loop(session: str, interval: int = 300) -> None:
    """每 interval 秒向 Colab 内核发送一次轻量健康检查，防止空闲回收，同时自动拉起异常退出的代理/隧道。"""
    import time
    ping_code = (
        "import time, subprocess\n"
        "msgs = []\n"
        "if 'proxy_proc' in globals() and proxy_proc.poll() is not None:\n"
        "    proxy_proc = subprocess.Popen(['python3', '/content/keepalive_proxy.py'], env=PROXY_ENV, "
        "stdout=open('/content/keepalive_proxy.log', 'a'), stderr=subprocess.STDOUT, start_new_session=True)\n"
        "    msgs.append('proxy restarted')\n"
        "if 'tunnel' in globals() and tunnel.poll() is not None:\n"
        "    tunnel = subprocess.Popen(TUNNEL_CMD, env=TUNNEL_ENV, "
        "stdout=open('/content/cloudflared.log', 'a'), stderr=subprocess.STDOUT, start_new_session=True)\n"
        "    msgs.append('tunnel restarted')\n"
        "print(time.strftime('%H:%M:%S'), 'keepalive OK' if not msgs else ', '.join(msgs))\n"
    )
    print(f"🔄 启动保活心跳（会话 {session}，每 {interval}s 一次；执行 colab stop -s {session} 后会自动退出）", flush=True)
    env = _colab_env()
    consecutive_fail = 0
    while True:
        time.sleep(interval)
        res = subprocess.run(["colab", "exec", "--timeout", "60", "-s", session],
                             input=ping_code, text=True, capture_output=True, env=env)
        out = (res.stdout + res.stderr).strip()
        if res.returncode == 0:
            consecutive_fail = 0
            print(f"[keepalive] {out.splitlines()[-1] if out else 'OK'}", flush=True)
        else:
            consecutive_fail += 1
            print(f"[keepalive] 失败 ({consecutive_fail}/3): {out[-200:]}", flush=True)
            if "not found" in out.lower() or "404" in out or consecutive_fail >= 3:
                print(f"[keepalive] 会话 {session} 已停止或不可达，保活退出。", flush=True)
                break


def _prevent_sleep_macos() -> None:
    """在 macOS 上防止部署/保活期间系统自动休眠；随当前进程退出自动结束。"""
    if sys.platform == "darwin" and Path("/usr/bin/caffeinate").is_file():
        subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> None:
    _prevent_sleep_macos()
    ap = argparse.ArgumentParser(description="使用 google-colab-cli 部署 colab-llm 加固版服务")
    ap.add_argument("--model", choices=sorted(MODELS), default="glm", help="模型方案（默认 glm）")
    ap.add_argument("--session", "-s", default=None, help="Colab 会话名（默认与 --model 相同）")
    ap.add_argument("--gpu", default=None, help="GPU 型号（如 G4 / H100 / A100）")
    ap.add_argument("--reuse", action="store_true", help="复用已有会话，跳过 colab new")
    ap.add_argument("--from-step", type=int, default=1, help="从第几个 cell 开始执行（默认 1）")
    ap.add_argument("--test", action="store_true", help="部署完成后额外运行对话测速 cell")
    ap.add_argument("--no-write-env", action="store_true", help="不自动写入本地 .env")
    ap.add_argument("--sync-magpie", nargs="?", const="colab-glm", default=None,
                    help="部署完成后自动同步更新 Magpie provider（默认 id=colab-glm）")
    ap.add_argument("--keepalive", action="store_true", help="部署完成后持续运行每 5 分钟心跳保活防空闲回收")
    ap.add_argument("--keepalive-only", action="store_true", help="仅对已有会话运行保活心跳循环")
    args = ap.parse_args()

    spec = MODELS[args.model]
    session = args.session or args.model
    if args.keepalive_only:
        run_keepalive_loop(session)
        return

    gpu = args.gpu or spec["default_gpu"]
    nb_path = REPO_DIR / spec["notebook"]
    if not nb_path.exists():
        sys.exit(f"找不到 Notebook: {nb_path}")

    if not args.reuse:
        run_cmd(["colab", "new", "-s", session, "--gpu", gpu])

    cells = [c for c in spec["deploy_cells"] if c >= args.from_step]
    if args.test and spec["test_cell"] >= args.from_step:
        cells.append(spec["test_cell"])

    captured_env: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="colab-llm-deploy-") as td:
        for cell_idx in cells:
            code = load_cell(nb_path, cell_idx, skip_drive_mount=True)
            script = Path(td) / f"step_{cell_idx}.py"
            script.write_text(code, encoding="utf-8")
            print(f"\n========== 执行 {nb_path.name} 第 {cell_idx} 步 ==========", flush=True)
            res = run_cmd(["colab", "exec", "--timeout", "0", "-s", session, "-f", str(script)], capture=True)
            captured_env.update(parse_env_output(res.stdout))

    if captured_env and not args.no_write_env:
        write_env_atomic(REPO_DIR / ".env", captured_env)
    if args.sync_magpie and captured_env:
        sync_magpie(args.sync_magpie, captured_env)

    print("\n部署步骤执行完毕。")
    print(f"  查看会话状态: colab status -s {session}")
    print(f"  测试对话:     python3 {REPO_DIR / 'chat.py'} \"你好\"")
    print(f"  后台保活:     python3 {REPO_DIR / 'scripts/deploy_colab.py'} --session {session} --keepalive-only")
    print(f"  用完关机:     colab stop -s {session}   # 务必释放 GPU 避免持续扣计算单元")
    if args.keepalive:
        run_keepalive_loop(session)


if __name__ == "__main__":
    main()
